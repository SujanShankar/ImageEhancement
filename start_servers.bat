@echo off
echo Starting Image Enhancer Servers...
echo.

echo Starting FastAPI server on port 5001...
start "FastAPI Server" cmd /k "cd backend && ..\.venv\Scripts\activate && python run_fastapi.py"

echo.
echo Starting Node.js server on port 5000...
start "Node.js Server" cmd /k "cd backend && npm start"

echo.
echo Starting React frontend on port 3000...
start "React Frontend" cmd /k "cd frontend && npm start"

echo.
echo All servers are starting...
echo FastAPI: http://localhost:5001
echo Node.js: http://localhost:5000  
echo React: http://localhost:3000
echo.
pause 