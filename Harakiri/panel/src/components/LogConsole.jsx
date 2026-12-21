import React, { memo, useEffect, useRef } from 'react';

// Sweeping stdout/stderr console. log: [{id, t, lvl, text}]
// Memoized with an append-only compare + stable keys (server-assigned id), so the
// 1.5 s poll only appends new DOM nodes instead of re-rendering hundreds of lines.
function LogConsole({ log }) {
  const boxRef = useRef(null);
  const stickRef = useRef(true);

  useEffect(() => {
    const el = boxRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [log]);

  function onScroll() {
    const el = boxRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  }

  return (
    <div className="panel">
      <h3>Engine Log <span className="hint">{log.length} lines</span></h3>
      <div className="logbox" ref={boxRef} onScroll={onScroll}>
        {log.map((l) => (
          <div key={l.id} className={'logline ' + l.lvl}>
            <span className="lt">{new Date(l.t).toLocaleTimeString('en-GB')}</span>{l.text}
          </div>
        ))}
      </div>
    </div>
  );
}

export default memo(LogConsole, (a, b) => {
  const la = a.log, lb = b.log;
  if (la === lb) return true;
  // skip re-render when nothing was appended and nothing scrolled off the front
  return la.length === lb.length &&
         (!la.length || (la[0].id === lb[0].id && la[la.length - 1].id === lb[lb.length - 1].id));
});