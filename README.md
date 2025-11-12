# Image Enhancer

A full-stack web application for AI-powered image enhancement using super-resolution and low-light enhancement models.

## Features

- **Super Resolution**: Upscale images using Real-ESRGAN, SwinIR, and StyleSwin models
- **Low-Light Enhancement**: Enhance dark images using Retinex, CLAHE, and denoising
- **Auto Detection**: Automatically choose the best enhancement pipeline based on image analysis
- **Modern UI**: Beautiful React frontend with drag-and-drop upload and before/after comparison

## Architecture

- **Frontend**: React.js (port 3000)
- **Backend API**: FastAPI (port 5001) - handles ML processing
- **Node.js Server**: Express.js (port 5000) - serves static files and provides fallback routes

## Setup Instructions

### 1. Install Dependencies

#### Backend (Python)
```bash
cd backend
pip install -r requirements.txt
```

#### Frontend (Node.js)
```bash
cd frontend
npm install
```

#### Backend (Node.js)
```bash
cd backend
npm install
```

### 2. Start the Servers

#### Option A: Use the batch script (Windows)
```bash
start_servers.bat
```

#### Option B: Start manually

**Terminal 1 - FastAPI Server:**
```bash
cd backend
python run_fastapi.py
```

**Terminal 2 - Node.js Server:**
```bash
cd backend
npm start
```

**Terminal 3 - React Frontend:**
```bash
cd frontend
npm start
```

### 3. Access the Application

- Frontend: http://localhost:3000
- FastAPI: http://localhost:5001
- Node.js: http://localhost:5000

## Usage

1. Open http://localhost:3000 in your browser
2. Click "Select Image" to choose an image file
3. Select the enhancement pipeline:
   - **Auto**: Automatically detects the best enhancement method
   - **Super-Resolution**: Upscales the image
   - **Low-Light Enhancement**: Enhances dark images
4. Choose your preferred model and settings
5. Click "Upscayl" to process the image
6. View the before/after comparison using the slider

## Troubleshooting

### Common Issues

1. **"Server error" when uploading images**
   - Make sure all three servers are running
   - Check that FastAPI server is on port 5001
   - Verify Python dependencies are installed

2. **ML processing fails**
   - Ensure all required Python packages are installed
   - Check that model weights are in the correct location
   - Run the test script: `cd backend && python test_ml.py`

3. **CORS errors**
   - The FastAPI server is configured to allow all origins in development
   - Check browser console for specific error messages

### Testing the ML Pipeline

Run the test script to verify the ML models work:
```bash
cd backend
python test_ml.py
```

### Health Checks

- FastAPI: http://localhost:5001/health
- Node.js: http://localhost:5000/api/health

## File Structure

```
ImageEnhancer/
├── backend/
│   ├── app.py                 # FastAPI server
│   ├── run_fastapi.py         # FastAPI startup script
│   ├── server.js              # Node.js server
│   ├── ml_entry.py            # ML pipeline entry point
│   ├── models/                # ML models
│   │   ├── super_resolution/  # SR models (Real-ESRGAN, SwinIR)
│   │   ├── low_light/         # LLIE models
│   │   └── quality/           # Image quality assessment
│   ├── utils/                 # Utility functions
│   ├── uploads/               # Uploaded images
│   └── outputs/               # Processed images
├── frontend/
│   ├── src/
│   │   ├── components/        # React components
│   │   └── App.js            # Main app component
│   └── package.json
└── start_servers.bat         # Windows startup script
```

## Models Used

- **Real-ESRGAN**: High-quality super-resolution
- **SwinIR**: Transformer-based super-resolution
- **Retinex**: Low-light enhancement with color restoration
- **CLAHE**: Contrast-limited adaptive histogram equalization

## Development

The application is designed with a modular architecture:
- FastAPI handles the ML processing
- Node.js serves static files and provides additional routes
- React frontend communicates directly with FastAPI for image processing
- CORS is properly configured for cross-origin requests
