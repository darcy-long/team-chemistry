// The percentage model for the pages: finds a play's bucket and gives its expected percentages, the same way
// src/bucket_model does (checked against the Python by test_model_js.py). M comes from build_pages.py: for each play type the
// recipe's columns, its fallback bucket, the shrink amount, the cut points and every bucket's counts.
//
//   estimate(kind, {outs, hit, x, y, ev, la})   outs 0/1/2, hit "G"/"L"/"F"/"P", x/y feet from home plate (+y toward center),
//                                               ev exit velocity (mph), la launch angle (degrees)
//   -> {go, safe, out (percent), n (plays in the bucket), nGroup (plays in the fallback group), bucket, fallback,
//       tables: with soft edges, each shifted table's {shift, n, nGroup, bucket, pct}; go/safe/out are their average}
function makeModel(M, Z) {
  const count = (cuts, v) => { let i = 0; for (const c of cuts) if (v > c) i++; return i; };      // a value on a cut goes in the lower group
  const wide = zone => zone === "IF" ? "infield" : /^(LF|RF)/.test(zone) ? "corner" : "gap or center";
  // hang time in seconds from exit velocity and launch angle: no air drag, ball leaves the bat a few feet up
  function hangTime(ev, la) {
    const vy = ev * 5280 / 3600 * Math.sin(la * Math.PI / 180);
    return (vy + Math.sqrt(vy * vy + 2 * M.gravity * M.contactHeight)) / M.gravity;
  }
  function values(kind, p, cuts) {
    const R = M.kinds[kind], C = cuts || R.cuts, zone = Z.zoneOf(p.x, p.y), air = "LFP".includes(p.hit);
    return {
      outs_group: p.outs >= 2 ? "2 outs" : "0-1 outs", outs_pre: String(p.outs), hittype: p.hit, zone, zone_wide: wide(zone),
      throw_dist: String(count(C.throw_dist, Z.throwDist(kind, p.x, p.y))),
      sc_launch_speed: R.cuts.sc_launch_speed ? String(count(R.cuts.sc_launch_speed, p.ev)) : "",
      hang_time_air: R.cuts.hang_time_air ? (air ? String(count(R.cuts.hang_time_air, hangTime(p.ev, p.la))) : "NA") : "",
      hang_time: R.cuts.hang_time ? String(count(R.cuts.hang_time, hangTime(p.ev, p.la))) : "",
    };
  }
  // one bucket table's chances (percent: went, safe, out) for a play: the bucket, shrunk toward its fallback group
  function oneTable(R, T, v) {
    const key = R.columns.map(c => v[c]).join("|"), fbKey = R.fallback.map(c => v[c]).join("|");
    const f = T.fine[key] || [0, 0, 0, 0], b = T.fb[fbKey] || [0, 0, 0, 0];
    const pct = [1, 2, 3].map(i => {
      const parent = b[0] > 0 ? b[i] / b[0] : R.rate[i] / R.rate[0];                 // the group's rate, or the play type's if the group is empty
      return (f[i] + R.shrink * parent) / Math.max(f[0] + R.shrink, 1e-9) * 100;
    });
    return {pct, n: f[0], nGroup: b[0], bucket: key, fallback: fbKey};
  }
  // With soft edges (R.parts) the chance is the average over the tables whose throw cuts are shifted a few feet. n, nGroup and
  // bucket are the unshifted bucket's (what the pages show as "this bucket"); tables lists each shifted bucket.
  function estimate(kind, p) {
    const R = M.kinds[kind], v = values(kind, p), base = oneTable(R, R, v);
    const tables = (R.parts || []).map(T => ({shift: T.shift, ...oneTable(R, T, values(kind, p, T.cuts))}));
    const pct = tables.length ? [0, 1, 2].map(i => tables.reduce((a, t) => a + t.pct[i], 0) / tables.length) : base.pct;
    return {go: pct[0], safe: pct[1], out: pct[2], n: base.n, nGroup: base.nGroup, bucket: base.bucket, fallback: base.fallback, tables};
  }
  const average = kind => M.kinds[kind].rate[1] / M.kinds[kind].rate[0] * 100;           // the play type's overall go percentage
  return {estimate, values, hangTime, average};
}
if (typeof module !== "undefined") module.exports = makeModel;
