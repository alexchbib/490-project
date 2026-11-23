export const fields = ['match_version', 'segment_id', 'decision', 'edge_id', 'reviewer', 'direction_evidence', 'section_id', 'match_evidence'];

export function validateReview(properties, review) {
  if (review.match_version !== properties.match_version || review.segment_id !== properties.segment_id) throw new Error('Review belongs to a different matching run.');
  if (!['pending', 'accept', 'reject', 'uncertain'].includes(review.decision)) throw new Error('Unknown decision.');
  if (review.decision === 'pending') return;
  if (!review.reviewer.trim()) throw new Error('Enter a reviewer name.');
  if (review.decision === 'accept') {
    if (properties.observation_unit === 'road_section') {
      if (!properties.candidates.some(c => String(c.section_id) === String(review.section_id))) throw new Error('Choose an eligible road section.');
      if (String(review.edge_id ?? '').trim()) throw new Error('Section reviews cannot assign directed edges.');
      if (!String(review.match_evidence ?? '').trim()) throw new Error('Accepting a section requires spatial match evidence.');
      return;
    }
    const candidate = properties.candidates.find(c => String(c.edge_id) === String(review.edge_id));
    if (!candidate || candidate.topology_orientation === 'topology_orientation_unverified') throw new Error('Choose an eligible edge with known graph orientation.');
    if (!review.direction_evidence.trim()) throw new Error('Accepting requires independent traffic-direction evidence.');
  }
}

export function reviewsCsv(features, drafts) {
  const quote = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
  const rows = features.map(f => {
    const p = f.properties;
    const review = drafts[p.segment_id] ?? {match_version: p.match_version, segment_id: p.segment_id,
      decision: p.review_status ?? 'pending', edge_id: p.edge_id ?? '', reviewer: p.reviewer ?? '', direction_evidence: p.direction_evidence ?? '',
      section_id: p.section_id ?? '', match_evidence: p.match_evidence ?? ''};
    validateReview(p, review);
    return fields.map(key => quote(review[key])).join(',');
  });
  return `${fields.join(',')}\r\n${rows.join('\r\n')}\r\n`;
}
