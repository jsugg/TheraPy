(() => {
  const module = `
    const bytes=a=>new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
    const equal=(a,b)=>a.length===b.length&&bytes(a).every((v,i)=>v===bytes(b)[i]);
    class Counter extends AudioWorkletProcessor {
      constructor(){super();this.cursor=0;this.anchor=null;this.seq=0;this.pending=[];
        this.port.onmessage=({data})=>this.pending.push(data.request);}
      process(inputs,outputs){
        const input=inputs[0]?.[0],output=outputs[0][0];
        if(input)output.set(input);else output.fill(0);
        const heard=output.findIndex(v=>v<0);
        if(this.anchor===null&&heard>=0)this.anchor=this.cursor+heard-(Math.round(-output[heard]*32768)-1);
        this.cursor+=output.length;
        this.port.postMessage({sequence:++this.seq,cursor:this.cursor,rampOffset:this.anchor,length:output.length,inputLength:input?.length??0,
          equal:equal(input??new Float32Array(output.length),output),requests:this.pending.splice(0)});
        return true;
      }
    }
    class Compare extends AudioWorkletProcessor {
      process(inputs,outputs){
        const n=outputs[0][0].length,parts=inputs.map(ch=>ch[0]??new Float32Array(n));
        this.port.postMessage({length:n,lengths:parts.map(p=>p.length),
          zeroEqual:equal(parts[0],parts[1]),unityEqual:equal(parts[2],parts[3])});
        outputs[0][0].fill(0);return true;
      }
    }
    registerProcessor('fixture-endpoint-counter',Counter);
    registerProcessor('fixture-endpoint-compare',Compare);
  `;
  const state=window.__endpointCounter={nodes:[],edges:[],errors:[]},loaded=new WeakSet();
  const add=AudioWorklet.prototype.addModule;
  AudioWorklet.prototype.addModule=function(url,...rest){
    const result=Reflect.apply(add,this,[url,...rest]);if(loaded.has(this))return result;loaded.add(this);
    const own=URL.createObjectURL(new Blob([module],{type:'text/javascript'}));
    return Promise.all([result,Reflect.apply(add,this,[own])]).then(([value])=>value).finally(()=>URL.revokeObjectURL(own));
  };
  const connect=AudioNode.prototype.connect,controllers=new WeakMap();
  const route=(source,target,output=0,input=0)=>Reflect.apply(connect,source,[target,output,input]);
  function initialize(input){
    if(controllers.has(input.node))return controllers.get(input.node);
    const context=input.context,original=context.createGain();route(input.silence,original);
    const tap=new AudioWorkletNode(context,'fixture-endpoint-counter',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
    const compare=new AudioWorkletNode(context,'fixture-endpoint-compare',{numberOfInputs:4,numberOfOutputs:1,
      outputChannelCount:[1],channelCount:1,channelCountMode:'explicit'});
    const entry={id:state.nodes.length+1,copies:[],controls:[],latest:{cursor:0,sequence:0},port:tap.port};
    state.nodes.push(entry);state.active=entry;
    tap.port.onmessage=({data})=>{
      entry.copies.push(data);entry.latest={cursor:data.cursor,sequence:data.sequence};
      if(data.rampOffset!==null)entry.rampOffset=data.rampOffset;
      for(const request of data.requests){const edge=state.edges.find(e=>e.request===request);if(edge)edge.hi={cursor:data.cursor,sequence:data.sequence};}
    };
    compare.port.onmessage=({data})=>entry.controls.push(data);
    route(original,tap);route(tap,input.node);
    for(const [value,slot] of [[0,0],[1,2]]){
      const direct=context.createGain(),copied=context.createGain();direct.gain.value=value;copied.gain.value=value;
      route(original,direct);route(tap,copied);route(direct,compare,0,slot);route(copied,compare,0,slot+1);
    }
    route(compare,context.destination);
    const controller={entry,original};controllers.set(input.node,controller);return controller;
  }
  AudioNode.prototype.connect=function(target,...rest){
    const output=window.__rampMic?.inputs?.find(row=>row.node===this);
    if(output&&target instanceof AudioWorkletNode){initialize(output);return Reflect.apply(connect,this,[target,...rest]);}
    const input=window.__rampMic?.inputs?.find(row=>row.node===target);
    if(this instanceof AudioBufferSourceNode&&input){route(this,initialize(input).original);return target;}
    return Reflect.apply(connect,this,[target,...rest]);
  };
  const dispatch=EventTarget.prototype.dispatchEvent;
  EventTarget.prototype.dispatchEvent=function(event){
    if(this!==document||!['therapy:voice-arm','therapy:voice-start','therapy:voice-end'].includes(event.type))
      return Reflect.apply(dispatch,this,[event]);
    const active=state.active,edge={request:state.edges.length+1,type:event.type,
      lo:active?{...active.latest}:null,counter:active?.id??null,
      before:typeof nativeGesture==='undefined'?null:nativeGesture};state.edges.push(edge);
    const result=Reflect.apply(dispatch,this,[event]);
    edge.id=(typeof nativeGesture==='undefined'?null:nativeGesture)??edge.before;
    active?.port.postMessage({request:edge.request});return result;
  };
})();
