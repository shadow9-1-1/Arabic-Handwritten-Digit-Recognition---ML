import {mkdir, readFile, writeFile, copyFile} from 'node:fs/promises'
await mkdir('dist/server',{recursive:true})
await mkdir('dist/.openai',{recursive:true})
const font = await readFile('worker/font.woff2','base64')
const license = await readFile('worker/OFL.txt','utf8')
const html = (await readFile('worker/page.html','utf8')).replace('FONT_BYTES',font)+'\n<!-- '+license+' -->'
const source = await readFile('worker/index.js','utf8')
await writeFile('dist/server/index.js', 'const page = '+JSON.stringify(html)+';\n'+source)
await copyFile('.openai/hosting.json','dist/.openai/hosting.json')
