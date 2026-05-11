from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from PIL import Image
import numpy as np
import joblib
import io
import os
import sqlite3
from passlib.context import CryptContext
from datetime import datetime
from typing import Optional
from contextlib import contextmanager
import secrets

app = FastAPI(title="Pneumonia Classification API")

# Add SessionMiddleware with a secret key
app.add_middleware(
    SessionMiddleware,
    secret_key=secrets.token_hex(32),  # Generate a random secret key
    session_cookie="session_cookie"
)

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup templates
templates = Jinja2Templates(directory="templates")

# Security setup
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Database connection manager
@contextmanager
def get_db():
    conn = sqlite3.connect('users.db', check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# Initialize database
def init_db():
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                hashed_password TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)
        conn.commit()

init_db()

# Load model and class names
try:
    model = joblib.load('svc_pipeline.pkl')
    CLASS_NAMES = ["Bacterial Pneumonia", "Viral Pneumonia"]
except Exception as e:
    raise RuntimeError(f"Failed to load model: {str(e)}")

# Helper functions
def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess the image to match model training format"""
    image = image.convert('RGB')
    image = image.resize((156, 156))
    img_array = np.array(image).flatten()
    return img_array

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def authenticate_user(db: sqlite3.Connection, username: str, password: str):
    cursor = db.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    if not user:
        return False
    if not verify_password(password, user["hashed_password"]):
        return False
    return user

def create_user(db: sqlite3.Connection, username: str, email: str, password: str):
    hashed_password = get_password_hash(password)
    cursor = db.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, email, hashed_password, created_at) VALUES (?, ?, ?, ?)",
            (username, email, hashed_password, datetime.now().isoformat())
        )
        db.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def get_current_user(request: Request):
    return request.session.get("user")

# Routes
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    return templates.TemplateResponse("about.html", {
        "request": request,
        "model_info": {
            "name": "Support Vector Classifier",
            "accuracy": "73.45%",
            "classes": CLASS_NAMES
        }
    })

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, message: Optional[str] = None):
    return templates.TemplateResponse("login.html", {"request": request, "message": message})

@app.post("/login", response_class=HTMLResponse)
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...)
):
    with get_db() as db:
        user = authenticate_user(db, username, password)
        if not user:
            return templates.TemplateResponse("login.html", {
                "request": request,
                "message": "Invalid username or password"
            })
        
        # Update last login
        cursor = db.cursor()
        cursor.execute(
            "UPDATE users SET last_login = ? WHERE username = ?",
            (datetime.now().isoformat(), username)
        )
        db.commit()
        
        request.session["user"] = {"username": username, "email": user["email"]}
        return RedirectResponse(url="/upload", status_code=303)

@app.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request, message: Optional[str] = None):
    return templates.TemplateResponse("signup.html", {"request": request, "message": message})

@app.post("/signup", response_class=HTMLResponse)
async def signup(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...)
):
    if password != confirm_password:
        return templates.TemplateResponse("signup.html", {
            "request": request,
            "message": "Passwords do not match"
        })
    
    if len(password) < 8:
        return templates.TemplateResponse("signup.html", {
            "request": request,
            "message": "Password must be at least 8 characters"
        })
    
    with get_db() as db:
        success = create_user(db, username, email, password)
        if not success:
            return templates.TemplateResponse("signup.html", {
                "request": request,
                "message": "Username or email already exists"
            })
    
    request.session["user"] = {"username": username, "email": email}
    return RedirectResponse(url="/upload", status_code=303)

@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    
    return templates.TemplateResponse("upload.html", {
        "request": request,
        "user": user
    })

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...)
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    
    if not file.content_type.startswith('image/'):
        return templates.TemplateResponse("upload.html", {
            "request": request,
            "user": user,
            "message": "File must be an image"
        })
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        processed_image = preprocess_image(image)
        prediction = model.predict([processed_image])[0]
        
        remedies = {
            "Bacterial Pneumonia": [
                "Antibiotics (e.g., amoxicillin, azithromycin)",
                "Rest and hydration",
                "Fever reducers (e.g., acetaminophen, ibuprofen)",
                "Follow up with healthcare provider"
            ],
            "Viral Pneumonia": [
                "Antiviral medications (if appropriate)",
                "Rest and hydration",
                "Fever reducers (e.g., acetaminophen, ibuprofen)",
                "Symptomatic treatment",
                "Follow up with healthcare provider"
            ]
        }
        
        return templates.TemplateResponse("result.html", {
            "request": request,
            "user": user,
            "prediction": CLASS_NAMES[prediction],
            "remedies": remedies[CLASS_NAMES[prediction]],
            "filename": file.filename
        })
    except Exception as e:
        return templates.TemplateResponse("upload.html", {
            "request": request,
            "user": user,
            "message": f"Error processing image: {str(e)}"
        })

@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/", status_code=303)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)