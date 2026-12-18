/** Bind notifications to the AudioContext/Node that owns this player. */
export function createPlayerObserver({context, node, currentContext, currentNode, stopping, played, retired}) {
  return (data) => {
    if (data.type !== 'h4_played') return false;
    const reason = currentNode() !== node || currentContext() !== context
      ? 'retired_player' : context.state === 'closed'
      ? 'closed_context' : stopping() ? 'stopping' : null;
    if (reason) retired(data, reason);
    else played(data, context);
    return true;
  };
}
