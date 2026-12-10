"""One-time Google Drive authorisation for DiscoNER (OAuth "Desktop app" client).

    export DISCONER_DRIVE_CLIENT_SECRET=client_secret.json
    python -m backend.drive_auth

A browser window opens; after you accept, the token is saved in data/drive_token.json
and the server uses it from then on (it refreshes itself).
"""
import os
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

from .drive import SCOPES, TOKEN_FILE


def main():
    secret = os.environ.get("DISCONER_DRIVE_CLIENT_SECRET")
    if not secret or not os.path.exists(secret):
        sys.exit("Set DISCONER_DRIVE_CLIENT_SECRET to the client_secret.json downloaded from Google Cloud Console.")
    creds = InstalledAppFlow.from_client_secrets_file(secret, SCOPES).run_local_server(port=0)
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(creds.to_json())
    print(f"Drive authorised. Token saved to {TOKEN_FILE}. Restart the DiscoNER server.")


if __name__ == "__main__":
    main()
