# Upstream components

The project's PolyForm Noncommercial license applies to project-owned material;
it does not replace or restrict the separate grants in the upstream code below.

- DINOv2 inference layers: facebookresearch/dinov2, commit 6a62615. Apache-2.0 text in `dinov2/LICENSE`; imports namespaced locally.
- CLIP visual ResNet: openai/CLIP. MIT text in `CLIP-LICENSE.txt`; text encoder and unused attention pooling omitted.

The inference loader retrieves DeepGaze from its author. The fixation bandwidth
selector is implemented by Salunblo. See [third-party provenance](../../../THIRD_PARTY.md)
for references, modifications and upstream terms.
