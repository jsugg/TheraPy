import assert from 'node:assert/strict';
import {resolved_mapping} from './resolved_frame_mapping.js';
const initial={epoch:'e',sourceEpoch:'s',markId:'r',mappingPending:true,mappingValid:false,lowerKnown:true,frameLow:128};
const receipt={type:'frame-mark',epoch:'e',sourceEpoch:'s',source:1,markId:'r',frame:256};
const complete={...initial,mappingPending:false,mappingValid:true,frameHigh:256};
assert.equal(resolved_mapping(initial,[]),initial);
for(const mutation of [{markId:'wrong'},{epoch:'wrong'},{sourceEpoch:'wrong'},{source:2}])
  assert.equal(resolved_mapping(initial,[{...receipt,...mutation}],0,1),initial);
assert.deepEqual(resolved_mapping(initial,[receipt],0,1),{...complete,lowerKnown:true});
assert.deepEqual(resolved_mapping(initial,[{type:'frame-mapping',markId:'r',frameMapping:complete}]),complete);
for (const mutation of [{markId:'wrong'}, {epoch:'wrong'}, {sourceEpoch:'wrong'}])
  assert.equal(resolved_mapping(initial,[{type:'frame-mapping',markId:'r',frameMapping:{...complete,...mutation}}]),initial);
assert.equal(resolved_mapping(initial,[{type:'frame-mapping',markId:'wrong',frameMapping:complete}]),initial);
assert.equal(resolved_mapping(undefined,[receipt]),undefined);
assert.equal(resolved_mapping({...initial,lowerKnown:false},[receipt]).mappingPending,true);
assert.equal(resolved_mapping({...initial,lowerKnown:false},[receipt],0,1).frameLow,0);
console.log('PASS absent/wrong-id/wrong-epoch/wrong-source, raw receipt, completed input, first-block fallback, pending value');
