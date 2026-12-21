"""Sign-in screen shown before anything else when accounts are on."""

import streamlit as st

from components.ui import esc, icon_svg
from utils import auth, config
from utils.errors import AppError


def _sign_in(user: dict) -> None:
    st.session_state.user = {"id": user["id"], "username": user["username"]}


def render_auth() -> None:
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        st.markdown(
            f"""<div class="brand" style="justify-content:center;padding-top:3rem">
                  <div class="brand-logo">{icon_svg("sparkles", 18)}</div>
                  <div class="brand-name" style="color:inherit!important">{esc(config.APP_NAME)}</div>
                </div>
                <p style="text-align:center;opacity:.75;margin-bottom:1.2rem">
                  Sign in to your private workspace. Your documents and chats are visible only to you.
                </p>""",
            unsafe_allow_html=True,
        )
        if config.guests_enabled():
            if st.button(
                "Continue as guest",
                key="guest_button",
                icon=":material/person:",
                use_container_width=True,
                help=f"A temporary private workspace, deleted after {config.GUEST_HOURS} hours.",
            ):
                try:
                    _sign_in(auth.create_guest())
                    st.rerun()
                except AppError as error:
                    st.error(error.user_message, icon=":material/error:")
            st.markdown(
                '<p style="text-align:center;opacity:.6;margin:.4rem 0 0">or use an account to keep your files</p>',
                unsafe_allow_html=True,
            )
        login_tab, signup_tab = st.tabs(["Log in", "Create account"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", key="login_username", autocomplete="username")
                password = st.text_input("Password", type="password", key="login_password", autocomplete="current-password")
                submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
            if submitted:
                try:
                    _sign_in(auth.login(username, password))
                    st.rerun()
                except AppError as error:
                    st.error(error.user_message, icon=":material/error:")

        with signup_tab:
            with st.form("signup_form"):
                username = st.text_input(
                    "Username", key="signup_username", help="3 to 32 characters: letters, numbers, . - _"
                )
                password = st.text_input(
                    "Password", type="password", key="signup_password",
                    help=f"At least {auth.MIN_PASSWORD_LENGTH} characters.", autocomplete="new-password",
                )
                again = st.text_input("Repeat password", type="password", key="signup_again", autocomplete="new-password")
                submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if submitted:
                if password != again:
                    st.error("The two passwords do not match.", icon=":material/error:")
                else:
                    try:
                        _sign_in(auth.register(username, password))
                        st.rerun()
                    except AppError as error:
                        st.error(error.user_message, icon=":material/error:")
