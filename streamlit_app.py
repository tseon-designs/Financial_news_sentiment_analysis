"""
streamlit_app.py
================
Streamlit Community Cloud entrypoint.
Simply imports the main Streamlit application logic from app.py
and runs it. This keeps the repository root clean while satisfying
Streamlit Cloud's default entrypoint discovery.
"""

from app import main

# Call main() unconditionally so that Streamlit executes the app
# both locally (streamlit run streamlit_app.py) and on Streamlit
# Cloud, where __name__ is NOT '__main__' but the script is still
# re-executed on every rerender.
main()
