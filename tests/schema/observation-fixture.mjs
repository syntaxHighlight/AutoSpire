// Read fixed native captures made before the decision envelope was flattened.
// Keep the recorded mechanism values, language and order for projection tests.
export function observationFixture(value) {
  if (Array.isArray(value)) return value.map(observationFixture);
  if (value === null || typeof value !== 'object') return value;
  const { policy_wire, ...record } = value;
  const publication = record.autospire;
  if (record.type === 'decision' && publication?.schema === 'autospire-observation-v4') {
    const { state, ...extensions } = publication;
    const frame = {
      ...state,
      ...record,
      autospire: { ...extensions, schema: 'autospire-observation-v5' },
    };
    if (Array.isArray(extensions.legal_actions)) {
      frame.autospire.legal_actions = extensions.legal_actions.map(({ tokens, ...route }) => route);
    }
    if (frame.decision === 'shop' && Array.isArray(frame.relics)) {
      frame.relics = frame.relics.map(row => {
        if (!row.relic_inspection) return row;
        const { rarity_label, flavor, ...inspection } = row.relic_inspection;
        return { ...row, relic_inspection: inspection };
      });
    }
    return observationFixture(frame);
  }
  return Object.fromEntries(Object.entries(record).map(([key, item]) => [key, observationFixture(item)]));
}

export function parseObservationFixture(text) {
  return observationFixture(JSON.parse(text));
}
