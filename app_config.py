import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def get_config_value(name: str, default: str = "") -> str:
    environment_value = os.getenv(name)
    if environment_value and environment_value.strip():
        return environment_value.strip()

    try:
        value = st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        value = default

    if not isinstance(value, str):
        raise TypeError(f"Configuration value {name} must be a string.")
    return value.strip()
