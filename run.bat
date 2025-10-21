@echo off
echo Activating virtual environment...
call .\venv\Scripts\activate

echo Starting the application...
streamlit run run.py

pause 