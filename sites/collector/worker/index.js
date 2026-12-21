// The build embeds the static Arabic page in this Worker.
const headers = {
  "cache-control":"no-store",
  "referrer-policy":"no-referrer",
  "x-robots-tag":"noindex, nofollow",
  "x-content-type-options":"nosniff",
  "content-security-policy":"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; font-src data:; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
}
function reply(status, body = {}) {
  return Response.json(body, {status, headers})
}
// Only the owner-private dashboard can issue a short-lived review ticket.
const dashboard = 'https://bi-khattak-review-253.shadow-6431.chatgpt.site'
async function review(request, env) {
  if (request.headers.get('Origin') !== dashboard || !env.REVIEW_SIGNING_KEY) return reply(403)
  const cors = {...headers, 'access-control-allow-origin':dashboard,'vary':'Origin'}
  if (request.method === 'OPTIONS') {
    return new Response(null, {status:204, headers:{...cors,
      'access-control-allow-methods':'GET', 'access-control-allow-headers':'X-Review, X-After',
      'access-control-max-age':'600'}})
  }
  const deny = () => new Response(null,{status:403,headers:cors})
  const ticket = request.headers.get('X-Review') || ''
  if (request.method !== 'GET' || !/^\d{13}\.[a-f0-9]{64}$/.test(ticket)) return deny()
  const [expires,hex] = ticket.split('.')
  if (Number(expires) < Date.now() || Number(expires) > Date.now()+60000) return deny()
  const enc = new TextEncoder()
  const key = await crypto.subtle.importKey('raw',enc.encode(env.REVIEW_SIGNING_KEY),
    {name:'HMAC',hash:'SHA-256'},false,['verify'])
  const signature = Uint8Array.from(hex.match(/../g),x=>parseInt(x,16))
  const ok = await crypto.subtle.verify('HMAC',key,signature,enc.encode('handwriting-review:'+expires))
  if (!ok) return deny()
  const after = Number(request.headers.get('X-After') || 0)
  if (!Number.isSafeInteger(after) || after < 0) return deny()
  const {results}=await env.DB.prepare('SELECT seq, strokes FROM writers WHERE seq > ? ORDER BY seq').bind(after).all()
  return Response.json(results.map(row=>({seq:row.seq,digits:JSON.parse(row.strokes)})),{headers:cors})
}
function validDigit(lines, digit) {
  if (!Array.isArray(lines) || !lines.length || lines.length > 32) return false
  let length = 0, points = 0
  for (const line of lines) {
    if (!Array.isArray(line) || !line.length) return false
    for (let i=0; i<line.length; ++i) {
      const p = line[i]
      if (!Array.isArray(p) || p.length !== 2 ||
          !p.every(x => Number.isInteger(x) && x>=0 && x<=511)) return false
      if (++points > 3000) return false
      if (i) length += Math.hypot(p[0]-line[i-1][0], p[1]-line[i-1][1])
    }
  }
  return digit === 0 || length >= 24
}
export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url)
    if (pathname === '/api/review') return review(request,env)
    if (pathname === '/' && request.method === 'GET')
      return new Response(page, {headers:{...headers,'content-type':'text/html; charset=utf-8'}})
    if (pathname === '/api/export' && request.method === 'GET') {
      if (!env.DRAW_EXPORT || request.headers.get("X-Project-Key") !== env.DRAW_EXPORT) return reply(403)
      const {results} = await env.DB.prepare('SELECT seq, strokes FROM writers ORDER BY seq').all()
      return reply(200, results.map(r=>({seq:r.seq, digits:JSON.parse(r.strokes)})))
    }
    if (!['/api/check','/api/submit'].includes(pathname) || request.method !== 'POST') return reply(404)
    if (!env.DRAW_INVITE || request.headers.get("X-Invitation") !== env.DRAW_INVITE) return reply(403)
    if (pathname === '/api/check') return reply(200)
    if (request.headers.get('content-type') !== 'application/json') return reply(415)
    const size = Number(request.headers.get('content-length'))
    if (size > 240000) return reply(413)
    let data
    try {
      const body = await request.text()
      if (body.length > 240000) return reply(413)
      data = JSON.parse(body)
    } catch { return reply(400) }
    if (data?.consent !== true || typeof data.id !== 'string' || !/^[0-9a-f]{32}$/.test(data.id)
        || !Array.isArray(data.digits) || data.digits.length !== 10 || !data.digits.every(validDigit)) return reply(422)
    const strokes = JSON.stringify(data.digits)
    if (new Set(data.digits.map(d=>JSON.stringify(d))).size !== 10) return reply(422)
    // One row for all ten digits. A retry after a lost response returns the original success.
    await env.DB.prepare('INSERT OR IGNORE INTO writers (submission, strokes) SELECT ?,? WHERE (SELECT COUNT(*) FROM writers) < 50')
      .bind(data.id, strokes).run()
    const row = await env.DB.prepare('SELECT submission FROM writers WHERE submission = ? OR strokes = ?')
      .bind(data.id, strokes).first()
    if (!row) return reply(429)
    return row.submission === data.id ? reply(200,{saved:true}) : reply(409)
  }
}
