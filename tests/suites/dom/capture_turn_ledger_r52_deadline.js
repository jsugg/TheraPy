(createCaptureCore, lifecycle, render, checkOwnership) => {
  const result = lifecycle.deadlineReceipt(createCaptureCore, render);
  if (render) {
    const boundedFallback = result => {
      const proposal = result.proposals[0];
      const draft = result.outcomes[0];
      if (result.faults.length || result.proposals.length !== 1 || !proposal.exact
        || result.outcomes.length !== 1 || draft.type !== "draft" || !draft.exact
        || draft.at > proposal.at + 11000) {
        throw new Error(JSON.stringify(result));
      }
    };
    boundedFallback(result);
    checkOwnership(result, {successor:"cancel"});
    for (const successor of ["on-time-release", "release"]) {
      const twin = lifecycle.deadlineReceipt(createCaptureCore,render,{successor});
      boundedFallback(twin);
      checkOwnership(twin, {successor});
    }
    return;
  }
  const proposal = result.proposals[0];
  const draft = result.outcomes[0];
  if (result.faults.length || result.proposals.length !== 1 || !proposal.exact
    || result.outcomes.length !== 1 || draft.type !== "draft" || !draft.exact
    || draft.end !== proposal.end || draft.at > proposal.at + 11000) {
    throw new Error(JSON.stringify(result));
  }
}
