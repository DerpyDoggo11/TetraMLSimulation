// Cloudflare Pages Function: HTTP Basic Auth in front of the whole dashboard.
// The password is read from the DASH_PASSWORD environment variable (set it in
// Cloudflare Pages -> Settings -> Variables and secrets), so it never lives in this public repo.
// Optional DASH_USER (defaults to "tetra").
export async function onRequest(context) {
  const { request, env, next } = context;
  const USER = env.DASH_USER || "tetra";
  const PASS = env.DASH_PASSWORD;

  if (!PASS) {
    return new Response(
      "Dashboard locked: set DASH_PASSWORD in Cloudflare Pages → Settings → Variables and secrets, then redeploy.",
      { status: 503, headers: { "content-type": "text/plain" } });
  }

  const header = request.headers.get("Authorization") || "";
  if (header.startsWith("Basic ")) {
    let decoded = "";
    try { decoded = atob(header.slice(6)); } catch (e) { decoded = ""; }
    const i = decoded.indexOf(":");
    const u = i < 0 ? decoded : decoded.slice(0, i);
    const p = i < 0 ? "" : decoded.slice(i + 1);
    if (u === USER && p === PASS) return next();
  }

  return new Response("Authentication required.", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="Tetra DRL dashboard", charset="UTF-8"' },
  });
}
