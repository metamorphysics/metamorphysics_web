// node bundle.mjs: every file under wgsl/ into wgsl.json, which the page loads in one go.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
const root = new URL('./wgsl/', import.meta.url), files = readdirSync(root, { recursive: true }).filter((f) => f.endsWith('.wgsl')).sort();
writeFileSync(new URL('./wgsl.json', import.meta.url), JSON.stringify(Object.fromEntries(files.map((f) => [f, readFileSync(new URL(f, root), 'utf8')])), null, 1));
console.log(files.length, 'files');
