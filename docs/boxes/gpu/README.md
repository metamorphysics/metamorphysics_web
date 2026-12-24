# Bullet 4 on WebGPU: the pallet demo

The boxes and pallets of [`../`](../), simulated on the graphics processor in the browser. The physics is a port of
Bullet 4's CUDA kernels (commit `923d366`) to WGSL, kernel by kernel: the same arguments, data layout, algorithm and
order of arithmetic.

URL options: `?pallets=1|4|8|20` (a side), `?contacts=dat|speculative|discrete`, `?stack`.

## Files

| File | |
| --- | --- |
| `index.html`, `main.js` | the page: buttons, dragging, the clock, the read-outs |
| `render.js` | the pictures (WebGPU, no textures) |
| `engine.js` | one step of the simulation: which kernels run, in which order, on which buffers |
| `scene_pallets.js`, `scene_state.js` | the boxes, the pallets, and their state just before the impact |
| `gpu.js` | compiles and launches kernels the way CUDA launches them |
| `kernels*.js` | every kernel's arguments |
| `wgsl/` | the kernels, one file each, named after the CUDA kernel |
| `wgsl.json` | all of `wgsl/` in one file, which is what the page loads. **Run `node bundle.mjs` after changing a kernel.** |

## Ported

Bounding boxes, sweep and prune, radix sort and prefix scans, separating axis test and clipping for boxes, contact
reduction, batching, the PGS manifold solver (warm start, substeps, soft contacts, relaxation, speculative contacts,
rest offset), and DaT (`dat_kernels_cuda.cu`).

Not Bullet's: `wgsl/demo/` (the finger's spring, the overlap ruler, the bookkeeping between steps).

## Left out or different

* Boxes only: no other shapes, meshes, joints, sleeping or contact recycling.
* Batching uses a table of 4096 slots instead of 8192, to fit a phone's 32 KB of workgroup memory. The batches of the
  two captured frames tested come out the same.
* The solver's grid has one layer, since pallets stand side by side.

## Needs

WebGPU with 16 storage buffers per shader stage and 32 KB of workgroup memory: iOS 26, or a recent Chrome, Edge or
Safari. Without it the page links to the version that runs on the processor.
