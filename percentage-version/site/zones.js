// The zone rules from buckets.py (zone_of, throw_dist_bins), for the HTML pages. Each page loads it
// with a script tag. test_zones.py checks it against the Python, so the two cannot drift apart.
// P comes from build_pages.params(): infieldDepth, sprayUppers, sprayZones, spots, closeCut, kinds.
function makeZones(P) {
  const DEG = 180 / Math.PI;
  // x, y in feet from home plate, +y toward center field
  function zoneOf(x, y) {
    if (Math.hypot(x, y) < P.infieldDepth) return "IF";
    const angle = Math.atan2(x, y) * DEG;
    let i = 0;
    for (const u of P.sprayUppers) if (angle > u) i++;      // bins are (lo, hi], like pandas.cut
    const z = P.sprayZones[i];
    let f = Infinity;
    for (const s of P.spots) f = Math.min(f, Math.hypot(x - s[0], y - s[1]));
    return z + (f < P.closeCut[z] ? " close" : " far");
  }
  // 0 (shortest) up to the number of bins minus 1 (longest): the throw to the base this kind of chance is heading for
  function throwBin(kind, x, y) {
    const k = P.kinds[kind], d = Math.hypot(x - k.tx, y - k.ty);
    let i = 0;
    for (const u of k.throw) if (d > u) i++;
    return i;
  }
  // feet from a spot to the base this kind of chance is heading for
  function throwDist(kind, x, y) {
    const k = P.kinds[kind];
    return Math.hypot(x - k.tx, y - k.ty);
  }
  return {zoneOf, throwBin, throwDist};
}
if (typeof module !== "undefined") module.exports = makeZones;
