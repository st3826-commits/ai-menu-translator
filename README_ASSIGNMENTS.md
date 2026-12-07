# Existing Course Features

The menu app shares a FastAPI server with the earlier course features.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Return a greeting |
| POST | `/generate` | Generate text with a bigram model |
| GET | `/embedding?word=love` | Return a word vector |
| POST | `/classify` | Classify an uploaded image |
| POST | `/generate_with_rnn` | Generate text with an LSTM |
| GET | `/generate_with_gan` | Generate an MNIST digit grid |
| GET | `/generate_with_diffusion` | Generate a CIFAR-10 image grid |
| GET | `/generate_with_ebm` | Generate an image grid with an energy model |

Use the API docs to try the endpoints. The saved model files are in `models/`; model and training code is in `app/` and `helper_lib/`.

The embedding endpoint requires spaCy's `en_core_web_md` package. See the main README for installation and startup commands.

The original notebooks, training data, and Git history remain in the original course project. They are not included in this runtime package. Existing image-generation models may return blurry or unclear results.
