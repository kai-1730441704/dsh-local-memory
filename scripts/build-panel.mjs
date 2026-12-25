import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const PANEL_DIR = path.join(REPO_ROOT, 'plugins', 'dsh-memory-panel');
const SRC_DIR = path.join(PANEL_DIR, 'src-client');
const ENTRY_TSX = path.join(SRC_DIR, 'entry.tsx');
const ENTRY_CSS = path.join(SRC_DIR, 'entry.css');
const OUT_FILE = path.join(PANEL_DIR, 'client.js');

export const ALLOWED_EXTERNALS = Object.freeze([
  'react',
  'react/jsx-runtime',
  'react-dom',
  'react-dom/client',
  '@tanstack/react-virtual',
  'zod',
]);
const ALLOWED_EXTERNAL_SET = new Set(ALLOWED_EXTERNALS);

function loadEsbuild() {
  const req = createRequire(import.meta.url);
  const candidates = [
    () => req('esbuild'),
    () => createRequire(path.join(PANEL_DIR, 'package.json'))('esbuild'),
  ];
  const envPath = String(process.env.ESBUILD_PATH || '').trim();
  if (envPath) {
    const resolved = path.resolve(envPath);
    candidates.push(() => {
      if (fs.existsSync(resolved) && fs.statSync(resolved).isDirectory()) {
        const mainJs = path.join(resolved, 'lib', 'main.js');
        return req(fs.existsSync(mainJs) ? mainJs : resolved);
      }
      return req(resolved);
    });
  }

  let lastErr;
  for (const attempt of candidates) {
    try {
      const mod = attempt();
      if (mod && typeof mod.build === 'function') return mod;
    } catch (err) {
      lastErr = err;
    }
  }
  throw new Error(
    `Unable to resolve esbuild. Install esbuild in node_modules or set ESBUILD_PATH to esbuild/lib/main.js. (${lastErr?.message || 'not found'})`,
  );
}

function isInsideDir(targetPath, parentDir) {
  const rel = path.relative(parentDir, targetPath);
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

function createAllowlistPlugin() {
  return {
    name: 'dsh-panel-external-allowlist',
    setup(build) {
      build.onResolve({ filter: /.*/ }, (args) => {
        if (args.kind === 'entry-point') return null;
        const spec = args.path;
        if (spec.startsWith('.') || path.isAbsolute(spec)) {
          const base = args.resolveDir || SRC_DIR;
          const resolved = path.resolve(base, spec);
          if (!isInsideDir(resolved, SRC_DIR) && resolved !== SRC_DIR) {
            return {
              errors: [{
                text: `Relative import escapes src-client boundary: ${spec} (from ${args.importer})`,
              }],
            };
          }
          return null;
        }
        if (ALLOWED_EXTERNAL_SET.has(spec)) {
          return { path: spec, external: true };
        }
        return {
          errors: [{
            text: `Disallowed browser external import "${spec}" (from ${args.importer}). Allowed: ${ALLOWED_EXTERNALS.join(', ')}`,
          }],
        };
      });
    },
  };
}

function verifyInVm(source, expectedDeps) {
  const script = new vm.Script(source, { filename: 'dsh-memory-panel/client.js' });

  const mockReact = {
    createElement: (type, props, ...children) => ({ type, props, children }),
    Fragment: Symbol.for('react.fragment'),
    createContext: (value) => ({ Provider: () => null, _currentValue: value }),
    useContext: () => null,
    useId: () => 'id-0',
    useState: (init) => [typeof init === 'function' ? init() : init, () => {}],
    useReducer: (_r, init) => [init, () => {}],
    useRef: (init) => ({ current: init }),
    useMemo: (fn) => fn(),
    useCallback: (fn) => fn,
    useEffect: () => {},
    useLayoutEffect: () => {},
    useSyncExternalStore: (_sub, getSnap) => getSnap(),
  };
  const mockJsx = {
    jsx: mockReact.createElement,
    jsxs: mockReact.createElement,
    Fragment: mockReact.Fragment,
  };
  const requestedModules = new Set();
  const mockRequire = (id) => {
    if (!ALLOWED_EXTERNAL_SET.has(id)) {
      throw new Error(`Runtime require of disallowed module: ${id}`);
    }
    requestedModules.add(id);
    if (id === 'react') return mockReact;
    if (id === 'react/jsx-runtime') return mockJsx;
    return {};
  };

  function runApplyCheck(pluginDef, modeLabel) {
    if (!pluginDef || typeof pluginDef.apply !== 'function') {
      throw new Error(`[vm:${modeLabel}] Missing default.apply function`);
    }
    const registeredSlots = [];
    const registeredLocales = [];
    const mockCtx = {
      connection: { rpc: { call: async () => ({ ok: true, value: {} }) } },
      locale: {
        register: (ns, dicts) => { registeredLocales.push({ ns, dicts }); return () => {}; },
        bind: (ns) => (k) => `${ns}:${k}`,
      },
      effect: (fn) => { fn?.(); return () => {}; },
      slots: {
        inject: (_name, fn) => fn(),
        register: (meta, render) => { registeredSlots.push({ meta, render }); return () => {}; },
      },
    };
    pluginDef.apply(mockCtx);
    const hasSidebar = registeredSlots.some((s) => s.meta?.name === 'sidebar.panellist' && s.meta?.id === 'memory');
    const hasMain = registeredSlots.some((s) => s.meta?.name === 'main' && s.meta?.key === 'memory');
    if (!hasSidebar || !hasMain) {
      throw new Error(`[vm:${modeLabel}] Expected sidebar.panellist + main slots for "memory", got: ${JSON.stringify(registeredSlots.map(s => s.meta))}`);
    }
    if (!registeredLocales.some((l) => l.ns === 'memory.panel')) {
      throw new Error(`[vm:${modeLabel}] Expected memory.panel locale registration`);
    }
  }

  // Mode 1: Eager loader (window.__ModuleLoader__.require + load)
  let loadedEager = null;
  const eagerWin = {
    __ModuleLoader__: {
      require: mockRequire,
      load(desc) { loadedEager = desc; },
    },
  };
  const eagerGlobal = {
    window: eagerWin,
    globalThis: null,
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    URL,
    Date,
    Symbol,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    Object,
    Array,
    Number,
    String,
    Boolean,
    Math,
    JSON,
    RegExp,
  };
  eagerGlobal.globalThis = eagerGlobal;
  script.runInNewContext(eagerGlobal);
  if (!loadedEager || loadedEager.id !== 'dsh-memory-panel') {
    throw new Error('[vm:eager] __ModuleLoader__.load was not called with id "dsh-memory-panel"');
  }
  runApplyCheck(loadedEager.default, 'eager');

  // Mode 2: Deferred factory loader (window.__ModuleLoader__.load without eager require)
  let loadedDeferred = null;
  const deferredWin = {
    __ModuleLoader__: {
      load(desc) { loadedDeferred = desc; },
    },
  };
  const deferredGlobal = { ...eagerGlobal, window: deferredWin, globalThis: null };
  deferredGlobal.globalThis = deferredGlobal;
  script.runInNewContext(deferredGlobal);
  if (!loadedDeferred || loadedDeferred.id !== 'dsh-memory-panel' || typeof loadedDeferred.factory !== 'function') {
    throw new Error('[vm:deferred] __ModuleLoader__.load did not register factory function');
  }
  const returned = loadedDeferred.factory(mockRequire);
  if (typeof returned !== 'object' || typeof (returned?.apply || returned?.default?.apply) !== 'function') {
    throw new Error('[vm:deferred] factory(require) must return plugin exports');
  }
  runApplyCheck(returned.apply ? returned : returned.default, 'deferred');

  for (const dep of requestedModules) {
    if (!expectedDeps.includes(dep)) {
      throw new Error(`[vm] Unexpected runtime dependency: ${dep}`);
    }
  }
  return Array.from(requestedModules).sort();
}

async function main() {
  const esbuild = loadEsbuild();

  const cssBuild = await esbuild.build({
    entryPoints: [ENTRY_CSS],
    absWorkingDir: REPO_ROOT,
    bundle: true,
    write: false,
    minify: false,
    loader: { '.css': 'css' },
    legalComments: 'none',
  });
  const cssText = cssBuild.outputFiles[0].text;
  const cssHash = crypto.createHash('sha256').update(cssText, 'utf8').digest('hex').slice(0, 8);
  const cssVersion = `dsh-mem-panel-v1-${cssHash}`;

  const jsBuild = await esbuild.build({
    entryPoints: [ENTRY_TSX],
    absWorkingDir: REPO_ROOT,
    bundle: true,
    write: false,
    platform: 'browser',
    format: 'cjs',
    target: ['es2022'],
    jsx: 'automatic',
    metafile: true,
    define: {
      CSS_VERSION: JSON.stringify(cssVersion),
    },
    plugins: [createAllowlistPlugin()],
    legalComments: 'none',
  });

  const externalDeps = new Set();
  for (const outputMeta of Object.values(jsBuild.metafile.outputs)) {
    for (const imp of outputMeta.imports || []) {
      if (imp.external) {
        if (!ALLOWED_EXTERNAL_SET.has(imp.path)) {
          throw new Error(`Metafile check failed: disallowed external "${imp.path}"`);
        }
        externalDeps.add(imp.path);
      }
    }
  }

  const depsList = Array.from(externalDeps).sort();
  const jsBody = jsBuild.outputFiles[0].text;

  const lines = [
    '// Generated by scripts/build-panel.mjs from plugins/dsh-memory-panel/src-client/{entry.tsx,entry.css}.',
    '(function () {',
    '  \'use strict\';',
    `  const CSS_VERSION = ${JSON.stringify(cssVersion)};`,
    '  const PANEL_STYLE_ID = \'dsh-memory-panel-style\';',
    `  const PANEL_CSS = ${JSON.stringify(cssText)};`,
    `  const PANEL_DEPS = ${JSON.stringify(depsList)};`,
    '  function ensurePanelStyles() {',
    '    if (typeof document === \'undefined\' || !document.head) return;',
    '    const prev = document.getElementById(PANEL_STYLE_ID);',
    '    if (prev) {',
    '      if (prev.getAttribute(\'data-version\') === CSS_VERSION) return;',
    '      prev.remove();',
    '    }',
    '    const style = document.createElement(\'style\');',
    '    style.id = PANEL_STYLE_ID;',
    '    style.setAttribute(\'data-version\', CSS_VERSION);',
    '    style.textContent = PANEL_CSS;',
    '    document.head.appendChild(style);',
    '  }',
    '  function factory(require, exportsArg, moduleArg) {',
    '    ensurePanelStyles();',
    '    var module = moduleArg || { exports: exportsArg || {} };',
    '    var exports = exportsArg || module.exports;',
    jsBody,
    '    if (module.exports && module.exports !== exports && module.exports.default && !exports.default) {',
    '      exports.default = module.exports.default;',
    '    }',
    '    return module.exports;',
    '  }',
    '  const loader = globalThis.window?.__ModuleLoader__;',
    '  if (typeof loader?.load === \'function\') {',
    '    let loadedExports;',
    '    if (typeof loader.require === \'function\') {',
    '      const mod = { exports: {} };',
    '      factory(loader.require, mod.exports, mod);',
    '      loadedExports = mod.exports;',
    '    }',
    '    loader.load({',
    '      id: \'dsh-memory-panel\',',
    '      dependencies: PANEL_DEPS,',
    '      factory,',
    '      ...(loadedExports ? { ...loadedExports, exports: loadedExports } : {}),',
    '    });',
    '  }',
    '})();',
    '',
  ];
  const bundle = lines.join('\n');

  const verifiedDeps = verifyInVm(bundle, depsList);
  fs.writeFileSync(OUT_FILE, bundle, 'utf8');

  console.log(JSON.stringify({
    ok: true,
    output: OUT_FILE,
    bytes: Buffer.byteLength(bundle, 'utf8'),
    cssVersion,
    externals: verifiedDeps,
    vmVerified: true,
  }, null, 2));
}

main().catch((err) => {
  console.error('[build-panel] FAILED:', err?.stack || err);
  process.exitCode = 1;
});
