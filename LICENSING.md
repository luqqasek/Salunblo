# License scope

Salunblo's original project code and project-owned model artifacts are offered
by **Unblo, Inc.** under the **PolyForm Noncommercial License 1.0.0** in
[LICENSE](LICENSE). The official, unmodified license text is sourced from
https://polyformproject.org/licenses/noncommercial/1.0.0.txt, with Unblo, Inc.'s
`Required Notice:` copyright line appended as provided for by its Notices section.

For this grant, the covered software includes Salunblo's original code and the
project-owned portions of `population.pt`, `head.pt`, `pca.pt`, `initializers.pt`,
and `centers.json`. This grant extends only to rights held by Unblo, Inc.
It does not grant rights in upstream components that Unblo, Inc. does not hold.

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
- DeepGaze code, `deepgaze.pt`, and `centerbias.npy`: the author has not published
  a license for these components in the
  [pinned upstream repository](https://github.com/matthias-k/DeepGaze/tree/c7db17e2d1d7ea6468ffdee2cfaddf141095dcff).
  There is no license file, and the MIT license metadata in
  [`setup.py`](https://github.com/matthias-k/DeepGaze/blob/c7db17e2d1d7ea6468ffdee2cfaddf141095dcff/setup.py)
  is commented out. The loader downloads the code from that repository and the
  weights and center-bias template from its author's GitHub releases. These
  components are not bundled in the Salunblo distribution. Unblo, Inc. grants
  no rights to them; public download availability is not a license grant.
- `population.pt` includes a ResNet50 backbone initialized with torchvision's
  ImageNet-pretrained `ResNet50_Weights.IMAGENET1K_V1` weights and subsequently
  fine-tuned as part of Salunblo training. The
  [ImageNet access terms](https://image-net.org/accessagreement) restrict use of
  the ImageNet database to noncommercial research and educational purposes.
  [Torchvision's pretrained-weight notice](https://docs.pytorch.org/vision/stable/models.html#general-information-on-pre-trained-weights)
  states that pretrained models may have their own terms derived from their
  training datasets, and users must determine permission for their use case.
  These dataset terms are not a separately published license for `population.pt`;
  Unblo, Inc.'s license does not override any applicable upstream restrictions
  or grant additional rights in the upstream weights or ImageNet data.
- Other dependencies retain their own licenses.

See [THIRD_PARTY.md](THIRD_PARTY.md) for source provenance and modifications.

## Training data

Salunblo's project-trained weights were trained using the training partitions of
the following datasets, in addition to the upstream pretraining described above:

- **UEyes**, by Yue Jiang, Luis A. Leiva, Hamed Rezazadegan Tavakoli,
  Paul R. B. Houssel, Julia Kylmälä and Antti Oulasvirta:
  [official dataset release](https://zenodo.org/records/8010312), published under
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Mobile UI Saliency**, by Luis A. Leiva et al.:
  [official dataset page](https://userinterfaces.aalto.fi/mobile-saliency/).
  No dataset license is published on that page or included in the downloaded
  release used by this project.
- **WebSaliency**, by Souradeep Chakraborty et al.:
  [official dataset page](http://vision.cs.stonybrook.edu/~soura/websaliency.html).
  Its published terms prohibit commercial exploitation of the images and derived
  data, and prohibit further copying, publication or distribution of the dataset
  except for internal copies at a single site within the same organization.

These datasets are downloaded separately and are not included in the Salunblo
package. Unblo, Inc. does not grant rights to the datasets or replace their
authors' terms. See [dataset preparation](datasets/README.md) for the training
and evaluation split protocol.

## Future releases

Unblo, Inc. may offer future versions of its original code and project-owned model
artifacts under different license terms. Versions already released under PolyForm
Noncommercial 1.0.0 remain under that license, subject to its terms and the
third-party exclusions above; a later license change does not apply retroactively.
