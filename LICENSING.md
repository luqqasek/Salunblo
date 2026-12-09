# License scope

Salunblo's original project code and project-owned model artifacts are offered
under the **PolyForm Noncommercial License 1.0.0** in [LICENSE](LICENSE).
The official, unmodified license text is sourced from
https://polyformproject.org/licenses/noncommercial/1.0.0.txt.

For this grant, the covered software includes Salunblo's original code and the
project-owned portions of `population.pt`, `head.pt`, `pca.pt`, `initializers.pt`,
and `centers.json`. This grant extends only to rights held by the Salunblo licensors.
It does not grant rights in upstream components that those licensors do not hold.

The license permits noncommercial purposes, changes and redistribution on its
terms. It also explicitly permits the uses listed in its Personal Uses and
Noncommercial Organizations sections, including use by the listed educational,
charitable and public institutions regardless of their funding. Commercial use
outside those permissions requires a separate license from the relevant rights
holders. This is source-available software, not unrestricted open-source software.

## Third-party exclusions

The project license does not replace the terms of separately identifiable upstream
code or weights, and does not remove permissions granted by those upstream licenses:

- DINOv2 code and `dino.pt`: the upstream Apache-2.0 terms apply. See the bundled
  DINOv2 LICENSE (`src/salunblo/_vendor/dinov2/LICENSE` in the code repository,
  `DINOv2-LICENSE` in the weight bundle).
- OpenAI CLIP code and `clip_visual.pt`: the upstream MIT terms apply. See
  `src/salunblo/_vendor/CLIP-LICENSE.txt`, or `CLIP-LICENSE.txt` in the weight bundle.
- DeepGaze code, `deepgaze.pt`, `centerbias.npy`, and any upstream portions of other
  artifacts: their original terms continue to apply. The loader obtains these
  components externally from their author; they are not bundled in the Salunblo
  distribution or covered by Salunblo's project license.
- Other dependencies retain their own licenses.

See [THIRD_PARTY.md](THIRD_PARTY.md) for source provenance and modifications.
