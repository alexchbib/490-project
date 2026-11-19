import test from 'node:test';
import assert from 'node:assert/strict';
import {validateReview, reviewsCsv} from '../review/model.mjs';

const p = {match_version: 'm1', segment_id: 's1', candidates: [
  {edge_id: 7, topology_orientation: 'u_to_v'},
  {edge_id: 8, topology_orientation: 'topology_orientation_unverified'}]};
const review = {match_version: 'm1', segment_id: 's1', decision: 'accept', edge_id: '7',
  reviewer: 'Ibrahim', direction_evidence: 'Independently verified source direction contract'};

test('accepting a match requires an eligible oriented edge, reviewer, and direction evidence', () => {
  assert.doesNotThrow(() => validateReview(p, review));
  for (const change of [{edge_id: '9'}, {edge_id: '8'}, {direction_evidence: ''}, {reviewer: ' '}, {match_version: 'other'}]) {
    assert.throws(() => validateReview(p, {...review, ...change}));
  }
});

test('a spatial candidate alone remains pending in exported reviews', () => {
  const csv = reviewsCsv([{properties: p}], {});
  assert.match(csv, /"m1","s1","pending","","",""/);
  assert.doesNotMatch(csv, /accept/);
});

test('evidence with commas, quotes, and newlines is escaped without altering it', () => {
  const csv = reviewsCsv([{properties: p}], {s1: {...review, direction_evidence: 'field "flow", north\nverified'}});
  assert.match(csv, /"field ""flow"", north\nverified"/);
});

test('section acceptance needs spatial evidence and never assigns a directed edge', () => {
  const properties = {...p, observation_unit: 'road_section', candidates: [{section_id: 12, edge_id: 7}]};
  const sectionReview = {...review, edge_id: '', section_id: '12', direction_evidence: '', match_evidence: 'Reviewed the original road alignment'};
  assert.doesNotThrow(() => validateReview(properties, sectionReview));
  assert.throws(() => validateReview(properties, {...sectionReview, edge_id: '7'}));
  assert.throws(() => validateReview(properties, {...sectionReview, section_id: '13'}));
  assert.throws(() => validateReview(properties, {...sectionReview, match_evidence: ''}));
  assert.match(reviewsCsv([{properties}], {s1: sectionReview}), /"12","Reviewed the original road alignment"/);
});
