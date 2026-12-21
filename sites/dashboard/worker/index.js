// Sites requires the owner's account on both routes. Never change this Site to public.
const headers = {
  'cache-control': 'private, no-store',
  'referrer-policy': 'no-referrer',
  'x-robots-tag': 'noindex, nofollow',
  'x-content-type-options': 'nosniff',
  'content-security-policy': "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; font-src data:; connect-src 'self' https://bi-khattak-digits-253.shadow-6431.chatgpt.site; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
}
export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url)
    if (request.method !== 'GET') return new Response(null,{status:405,headers})
    if (pathname === '/') return new Response(page,{headers:{...headers,'content-type':'text/html; charset=utf-8'}})
    if (pathname !== '/api/ticket') return new Response(null,{status:404,headers})
    if (!env.REVIEW_SIGNING_KEY) return new Response(null,{status:503,headers})
    const expires = Date.now()+30000
    const enc = new TextEncoder()
    const key = await crypto.subtle.importKey('raw',enc.encode(env.REVIEW_SIGNING_KEY),
      {name:'HMAC',hash:'SHA-256'},false,['sign'])
    const signature = await crypto.subtle.sign('HMAC',key,enc.encode('handwriting-review:'+expires))
    const hex = Array.from(new Uint8Array(signature),b=>b.toString(16).padStart(2,'0')).join('')
    return Response.json({ticket:expires+'.'+hex},{headers})
  }
}
