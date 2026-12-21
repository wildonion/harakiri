@echo off
REM Start the Harakiri panel server (serves the React build + API on config.json port)
cd /d "%~dp0"
node server.js
