export const v2Routes = {
  contested_list: 'memory.contested_list',
  contested_resolve: 'memory.contested_resolve',
  memory_reactivate_cold: 'memory.reactivate_cold',
  prospective_list_due: 'prospective.list_due',
  prospective_consume: 'prospective.consume',
  prospective_upsert: 'prospective.upsert',
};

export const HTTP_STATUS_SYM = Symbol('httpStatus');

export const v2ReadFallbacks = {
  contested_list: { supported: false, items: [] },
  prospective_list_due: { supported: false, items: [] },
};
