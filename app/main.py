from pathlib import Path
import torch
from app.lstm_model import LSTMModel
from app.lstm_model import generate_with_rnn as generate_rnn_text

from fastapi import FastAPI, HTTPException, File, UploadFile, Query, Response
import spacy
from pydantic import BaseModel
from app.bigram_model import BigramModel
from app.cnn_api import classify_image as classify_image_handler
from app.gan_api import generate_with_gan as generate_gan_handler
from app.assignment4_api import generate_diffusion_png, generate_ebm_png


from app.menu.api import router as menu_router

app = FastAPI(title="AI Menu Translator & Food Assistant + Course APIs", version="1.0.0")
app.include_router(menu_router)
@app.post("/classify", tags=["Image classification"])
def classify_image(file: UploadFile = File(...)):
    return classify_image_handler(file=file)


@app.get(
    "/generate_with_gan",
    tags=["GAN"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def generate_with_gan(
    num_samples: int = Query(default=16, ge=1, le=64),
    seed: int = Query(default=42, ge=0, le=2147483647),
):
    return generate_gan_handler(
        num_samples=num_samples,
        seed=seed,
    )

nlp = spacy.load("en_core_web_md")

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]


bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )

    return {"generated_text": generated_text}

@app.get("/embedding")
def get_embedding(word: str):
    # Remove spaces before and after the input
    word = word.strip()

    if not word:
        raise HTTPException(
            status_code=400,
            detail="Please enter a word."
        )

    doc = nlp(word)

    if len(doc) != 1:
        raise HTTPException(
            status_code=400,
            detail="Please enter a single word."
        )

    token = doc[0]

    if not token.has_vector:
        raise HTTPException(
            status_code=404,
            detail="No embedding found for this word."
        )

    return {
        "word": token.text,
        "dimension": len(token.vector),
        "embedding": token.vector.tolist()
    }

@app.post("/generate_with_rnn")
def generate_with_rnn(request: TextGenerationRequest):
    if not 1 <= request.length <= 1000:
        raise HTTPException(
            status_code=400,
            detail="length must be between 1 and 1000"
        )

    seed_text = request.start_word.strip().lower()

    if not seed_text or len(seed_text) > 200:
        raise HTTPException(
            status_code=400,
            detail="start_word must contain 1 to 200 characters"
        )

    try:
        generated_text = generate_rnn_text(
            model=rnn_model,
            seed_text=seed_text,
            stoi=rnn_stoi,
            itos=rnn_itos,
            length=request.length,
            temperature=0.8
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return {"generated_text": generated_text}



checkpoint_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "module7_lstm.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

rnn_chars = checkpoint["chars"]
rnn_stoi = {
    char: index for index, char in enumerate(rnn_chars)
}
rnn_itos = {
    index: char for index, char in enumerate(rnn_chars)
}

rnn_model = LSTMModel(
    vocab_size=len(rnn_chars),
    embedding_dim=checkpoint["embedding_dim"],
    hidden_dim=checkpoint["hidden_dim"]
)

rnn_model.load_state_dict(checkpoint["model_state_dict"])
rnn_model.eval()

@app.get(
    "/generate_with_diffusion",
    tags=["Diffusion"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def generate_with_diffusion(
    num_samples: int = Query(default=5, ge=1, le=16),
    seed: int = Query(default=42, ge=0, le=2147483647),
    diffusion_steps: int = Query(default=100, ge=1, le=200)
):
    png = generate_diffusion_png(
        num_samples=num_samples,
        seed=seed,
        diffusion_steps=diffusion_steps
    )
    return Response(content=png, media_type="image/png")


@app.get(
    "/generate_with_ebm",
    tags=["EBM"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def generate_with_ebm(
    num_samples: int = Query(default=5, ge=1, le=16),
    seed: int = Query(default=42, ge=0, le=2147483647),
    sampling_steps: int = Query(default=100, ge=1, le=200)
):
    png = generate_ebm_png(
        num_samples=num_samples,
        seed=seed,
        sampling_steps=sampling_steps
    )
    return Response(content=png, media_type="image/png")