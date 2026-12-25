"""Loopback-only, offline Qwen3-Reranker inference service."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import logging
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
          '<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
DEFAULT_INSTRUCT = "Retrieve memory passages that answer the query or give the applicable rule."
C1_INSTRUCT = "Retrieve passages about the same topic, including relevant examples, partial clues and related rules."
STRICT_ATTR_INSTRUCT = (
    "Answer yes only if the Document directly answers the Query "
    "with the exact same person, entity, and specific aspect."
)
INFER_TRAIT_INSTRUCT = (
    "Answer yes if the Document reveals tastes, values, habits, or goals "
    "of the same person supporting this inference."
)
PARTIAL_FACT_INSTRUCT = (
    "Answer yes if the Document adds even one item, photo clue, or fact "
    "for the Query, even if other items are missing."
)
TEMPORAL_CLUE_INSTRUCT = (
    "Answer yes if the Document dates the queried event, including "
    "relative times tied to its header date or event order."
)
INSTRUCTS = {
    "default": DEFAULT_INSTRUCT,
    "clue": C1_INSTRUCT,
    "strict_attr": STRICT_ATTR_INSTRUCT,
    "infer_trait": INFER_TRAIT_INSTRUCT,
    "partial_fact": PARTIAL_FACT_INSTRUCT,
    "temporal_clue": TEMPORAL_CLUE_INSTRUCT,
}

TEMP = 2.5
log = logging.getLogger(__name__)


def format_input(instruct: str, query: str, document: str) -> str:
    return f"<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {document}"


def encode_inputs(tokenizer, query, docs, instruct, max_length, prefix_tokens, suffix_tokens):
    limit = max_length - len(prefix_tokens) - len(suffix_tokens)
    if limit <= 0:
        raise ValueError("max_length is too small for the Qwen3 template")
    body = tokenizer([format_input(instruct, query, doc) for doc in docs],
                     add_special_tokens=False, padding=False, truncation="longest_first", max_length=limit)
    ids = [prefix_tokens + tokens + suffix_tokens for tokens in body["input_ids"]]
    return ids


def score_margins(margins, temp):
    # Stable sigmoid for large negative margins or small request temperatures.
    scores = []
    for margin in margins:
        scaled = margin / temp
        exp = math.exp(-abs(scaled))
        scores.append(1 / (1 + exp) if scaled >= 0 else exp / (1 + exp))
    return scores


def focused_inputs(tokenizer, query, docs, instruct, width, prefix, suffix, centers):
    """Use the actual BPE boundaries. Return offsets, never the original text."""
    prompt = format_input(instruct,query,"")
    encoded = tokenizer([prompt+doc for doc in docs],add_special_tokens=False,
                        padding=False,truncation=False,return_offsets_mapping=True)
    room = width-len(prefix)-len(suffix)
    ids, spans = [], []
    for tokens, offsets, center, doc in zip(encoded["input_ids"],encoded["offset_mapping"],centers,docs):
        lo, hi = 0, len(doc)
        if len(tokens)>room:
            ends = [b for a,b in offsets]
            first = bisect_left(ends,len(prompt)+1)
            if first>=room:
                raise ValueError("query leaves no document tokens")
            target = bisect_left(ends,len(prompt)+center+1)
            start = max(first, min(target-(room-first)//2,len(tokens)-(room-first)))
            stop = start+(room-first)
            lo = max(0,offsets[start][0]-len(prompt))
            hi = max(0,offsets[stop-1][1]-len(prompt))
            tokens = tokens[:first]+tokens[start:stop]
        ids.append(prefix+tokens+suffix)
        spans.append([lo,hi])
    return ids,spans


def pack_rows(ids, group):
    """Minimize padding without changing sequences or splitting a forward pass."""
    best = [[i] for i in group]
    width = len(ids[group[0]])
    cost = width * len(group)
    for count in range((len(group)+1)//2, len(group)):
        rows = [[] for _ in range(count)]
        sizes = [0]*count
        for i in group:
            j = sizes.index(min(sizes))
            sizes[j] += len(ids[i])
            rows[j].append(i)
        # Account for extra attention work and bound the block mask size.
        trial = count*max(sizes)*(1+(max(sizes)-width)/2048)
        if max(sizes)<=512 and trial < cost:
            best, cost = rows, trial
    return best


class QwenModel:
    def __init__(self, torch, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        no_id, yes_id = (self.tokenizer.convert_tokens_to_ids(word) for word in ("no", "yes"))
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        ).eval().to("cuda")
        self.model = model.model
        self.fast_head = model.lm_head.weight[[no_id, yes_id]].detach()
        del model
        self.split_auto = False
        self.auto_mib = None
        self._base_free_mib = os.environ.pop("B6_BASE_FREE_MIB", None)
        self.margins("本地检索", ["检索预热" * 16, "短句"], C1_INSTRUCT, 128, centers=[0, 0])
        torch.cuda.synchronize()

    def prime_auto_budget(self, abort_check=None):
        if abort_check and abort_check():
            return
        self.margins("本地检索", ["检索预热" * 256] * 9 + ["短句"], DEFAULT_INSTRUCT, 384)
        self.torch.cuda.synchronize()
        baseline = self._base_free_mib
        if baseline is not None:
            free_mib = None
            try:
                from sandbox_v2.runtime_win import Nvml
                from contextlib import closing
                with closing(Nvml()) as nv:
                    free_mib = float(nv())
            except Exception:
                try:
                    free_bytes, _total_bytes = self.torch.cuda.mem_get_info()
                    free_mib = free_bytes / 1048576.0
                except Exception:
                    free_mib = None
            if free_mib is not None:
                self.auto_mib = float(baseline) - free_mib
                if self.auto_mib > 2580:
                    self.split_auto = True
                    self.torch.cuda.empty_cache()
                    if abort_check and abort_check():
                        return
                    self.margins("本地检索", ["检索预热" * 256] * 10, DEFAULT_INSTRUCT, 384)
                    self.torch.cuda.synchronize()

    def margins(self, query, docs, instruct, max_length, centers=None):
        if centers is None:
            ids = encode_inputs(self.tokenizer, query, docs, instruct, max_length, self.prefix, self.suffix)
            spans = None
        else:
            ids,spans = focused_inputs(self.tokenizer,query,docs,instruct,max_length,self.prefix,self.suffix,centers)
        torch = self.torch
        auto = max_length <= 384 and len(ids)<=10
        order = sorted(range(len(ids)),key=lambda i:-len(ids[i]))
        if auto and self.split_auto and len(ids)*len(ids[order[0]])>1920:
            # Minimize total padding with a per-bucket bound, then peak size.
            def cost(k):
                a,b = k*len(ids[order[0]]),(len(order)-k)*len(ids[order[k]])
                return max(0,max(a,b)-1920),a+b,max(a,b)
            mid = min(range(1,len(order)),key=cost)
            batches_in = [order[:mid],order[mid:]]
        else:
            size = 10 if auto else 8
            batches_in = [order[i:i+size] for i in range(0,len(order),size)]
        output = [None]*len(ids)
        batches = []
        with self.torch.inference_mode():
            for group in batches_in:
                rows = pack_rows(ids, group) if centers is not None else [[i] for i in group]
                width = max(sum(len(ids[i]) for i in row) for row in rows)
                pad = self.tokenizer.pad_token_id
                tokens, segments, positions, ends, order_out = [], [], [], [], []
                for row in rows:
                    values, blocks, offsets = [], [], []
                    for i in row:
                        values.extend(ids[i])
                        blocks.extend([i]*len(ids[i]))
                        offsets.extend(range(len(ids[i])))
                        ends.append(len(tokens)*width+len(values)-1)
                        order_out.append(i)
                    n = width - len(values)
                    tokens.append(values+[pad]*n)
                    segments.append(blocks+[-1]*n)
                    positions.append(offsets+[0]*n)
                inputs, blocks, positions = torch.tensor([tokens,segments,positions],device="cuda")
                # Explicit causal + key-padding mask keeps equal-length batches
                # on the same SDPA path as padded ones. Inferring is_causal for
                # all-valid masks otherwise loads a second GPU kernel workspace.
                pos = torch.arange(width, device="cuda")
                mask = ((pos[:, None] >= pos) & (blocks[:, :, None] == blocks[:, None, :]))[:, None]
                batches.append([len(group), len(ids[group[0]])])
                state = self.model(input_ids=inputs, attention_mask=mask,
                                   position_ids=positions,use_cache=False).last_hidden_state
                hidden = state.flatten(0,1).index_select(0,torch.tensor(ends,device="cuda"))
                del state
                logits = self.torch.nn.functional.linear(hidden, self.fast_head).float()
                for i, margin in zip(order_out, (logits[:, 1]-logits[:, 0]).tolist()):
                    output[i] = margin
                del hidden, logits
        if not all(map(math.isfinite, output)):
            raise ValueError("invalid margin")
        return output, batches, spans


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(5)
        super().setup()

    disable_nagle_algorithm = True

    def log_message(self, format, *args):
        log.debug(format, *args)

    def _reply(self, status, data):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def authorized(self):
        import secrets
        token = self.headers.get("Authorization", "")
        if token.isascii() and secrets.compare_digest(token, "Bearer " + self.server.key):
            return True
        self.close_connection = True
        self._reply(401, {"error":"unauthorized"})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path != "/health":
            self._reply(404, {"error":"not_found"})
            return
        self._reply(200, {"loaded_models":["0.6b"], "cuda_available":True,
                          "auto_mib":self.server.model.auto_mib, "split_auto":self.server.model.split_auto,
                          "dtype":str(self.server.model.fast_head.dtype), "temp":TEMP})

    def _payload(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 1024 * 1024:
            self.close_connection = True
            raise ValueError("invalid Content-Length")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("a JSON object is required")
        return data

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/rerank":
            self.close_connection = True
            self._reply(404, {"error":"not_found"})
            return
        try:
            data = self._payload()
            docs, query = data.get("docs"), data.get("query")
            limit = data.get("max_length", 448)
            centers = data.get("centers")
            instruct_mode = data.get("instruct_mode")
            if (not isinstance(query, str) or not isinstance(docs, list) or not 1 <= len(docs) <= 50
                    or not all(isinstance(doc, str) for doc in docs)
                    or type(limit) is not int or not 128 <= limit <= 448
                    or data.get("model", "0.6b") != "0.6b" or data.get("temp", TEMP) != TEMP):
                raise ValueError("invalid request")
            if instruct_mode is not None and (not isinstance(instruct_mode, str) or instruct_mode not in INSTRUCTS):
                raise ValueError("invalid instruct_mode")
            if centers is not None and (not isinstance(centers,list) or len(centers)!=len(docs)
                    or any(type(i)!=int or not 0<=i<=len(doc) for doc,i in zip(docs,centers))):
                raise ValueError("invalid centers")
            if getattr(self.server, "priming", False):
                waiting = getattr(self.server, "live_waiting", None)
                if waiting is not None:
                    waiting.set()
                acquired = self.server.busy.acquire(timeout=2.0)
            else:
                acquired = self.server.busy.acquire(False)
                if not acquired and getattr(self.server, "priming", False):
                    waiting = getattr(self.server, "live_waiting", None)
                    if waiting is not None:
                        waiting.set()
                    acquired = self.server.busy.acquire(timeout=2.0)
            if not acquired:
                self._reply(503, {"error":"busy"})
                return
            try:
                start = time.monotonic()
                if instruct_mode is not None:
                    instruction = INSTRUCTS[instruct_mode]
                else:
                    instruction = C1_INSTRUCT if centers is not None else DEFAULT_INSTRUCT
                margins, batches, spans = self.server.model.margins(query, docs, instruction, limit,centers)
                result = {"model_used":"0.6b", "margins":margins, "temp":TEMP,
                          "scores":score_margins(margins, TEMP), "batches":batches,
                          "elapsed_ms":round((time.monotonic()-start)*1000, 3)}
                if spans is not None:
                    result["document_spans"] = spans
            finally:
                self.server.busy.release()
            self._reply(200, result)
        except ValueError:
            self._reply(400, {"error":"bad_request"})
        except Exception:
            self._reply(500, {"error":"inference_failed"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", choices=["127.0.0.1"], required=True)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    key = os.environ.pop("B4_RERANK_KEY", "")
    if len(key) < 32 or args.port in (11434,18771) or not 1024 < args.port < 65536:
        parser.error("invalid local configuration")
    import torch
    with ThreadingHTTPServer((args.host, args.port), Handler, bind_and_activate=False) as server:
        server.allow_reuse_address = False
        server.server_bind()
        server.key = key
        server.busy = threading.Lock()
        server.priming = False
        server.live_waiting = threading.Event()
        server.model = QwenModel(torch, Path(args.model_dir))
        server.server_activate()

        def background_prime():
            if not server.busy.acquire(blocking=False):
                return
            server.priming = True
            try:
                server.model.prime_auto_budget(abort_check=server.live_waiting.is_set)
            except Exception:
                log.debug("background_prime skipped", exc_info=True)
            finally:
                server.priming = False
                server.busy.release()

        threading.Thread(target=background_prime, name="reranker-bg-prime", daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
