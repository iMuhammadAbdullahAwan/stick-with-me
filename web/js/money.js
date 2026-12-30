// Where each ringgit goes. Fees are CHIP's public prices (chip-in.asia/pricing, read Dec 28 2026).
export const WAYS = { qr: { name: 'DuitNow QR', fee: a => .01 * a }, wallet: { name: "E-wallet (Touch 'n Go, GrabPay, ShopeePay)", fee: a => .014 * a }, fpx: { name: 'Online banking (FPX)', fee: () => 1 } };
export const PLATFORM = .15; // share that keeps PetFinder.my running; the rest is the rescuer's
export const MIN = 3, MAX = 500, DAY = 5; // limits against test-card abuse
export function split(rm, way) { const sen = Math.round(rm * 100), fee = Math.max(1, Math.round(WAYS[way].fee(rm) * 100)), left = sen - fee, site = Math.round(left * PLATFORM); return { total: sen, fee, site, rescuer: left - site }; }
export const rm = sen => 'RM ' + (sen / 100).toFixed(2);
