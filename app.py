import streamlit as st

from src.dashboard import render_dashboard


def main() -> None:
    st.set_page_config(
        page_title="Pakistan Real Estate Valuation Engine", layout="wide"
    )
    render_dashboard()


if __name__ == "__main__":
    main()
