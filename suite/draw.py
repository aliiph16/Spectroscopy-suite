"""Drawing window (OpenChemLib) as a Streamlit component. Returns {"smiles", "ends", "atoms"}."""
import os
import streamlit.components.v1 as components

_window = components.declare_component(
    "draw_polymer", path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "drawing"))


def draw(start: str, key: str):
    return _window(start=start, key=key, default={"smiles": start, "ends": start.count("*"), "atoms": 1})
