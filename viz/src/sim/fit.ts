import type { SerializedNetwork } from './types';

/**
 * A network opened from a link, moved and scaled so that the whole of it is in view: centred on the origin, with its longest
 * side `span` units long. Networks use their own space units (a unit cube, micrometres, ...), the camera starts at a fixed
 * place. Positions and connection radii are scaled together; delays and weights are stored numbers, so the simulation is
 * the same. Returns a new object.
 */
export function fitToView(net: SerializedNetwork, span = 80): SerializedNetwork {
  if (net.neurons.length === 0) return net;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const n of net.neurons) {
    [n.x, n.y, n.z].forEach((v, k) => {
      lo[k] = Math.min(lo[k], v);
      hi[k] = Math.max(hi[k], v);
    });
  }
  const longest = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const scale = longest > 0 ? span / longest : 1;
  const mid = lo.map((v, k) => (v + hi[k]) / 2);
  return {
    ...net,
    neurons: net.neurons.map((n) => ({
      ...n,
      x: (n.x - mid[0]) * scale,
      y: (n.y - mid[1]) * scale,
      z: (n.z - mid[2]) * scale,
      connRadius: n.connRadius * scale,
    })),
  };
}
