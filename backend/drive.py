"""Optional Google Drive storage.

When it is configured, DiscoNER keeps a copy of its data in a Drive folder:
  DiscoNER/originals/    every uploaded file, as it was uploaded (PDF, HTML, ...)
  DiscoNER/annotations/  one JSON per document, updated at every save
  DiscoNER/backups/      database snapshots (POST /api/drive/backup)
and can import all the files of a Drive folder as new documents (POST /api/drive/import).

The database stays the place where the app reads and queries data (fast, indexed);
Drive is the shared, durable file store that the whole team can open.

Configuration (environment variables), one of:
  DISCONER_DRIVE_CLIENT_SECRET=client_secret.json   OAuth "Desktop app" client; run
                                                    `python -m backend.drive_auth` once
  DISCONER_DRIVE_SERVICE_ACCOUNT=key.json           service account (use a Shared Drive)
optional:
  DISCONER_DRIVE_FOLDER=<folder id>                 parent folder (default: a new "DiscoNER" folder)
Without any of these the app runs normally and Drive is simply off.
"""
import io
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .db import DATA_DIR

log = logging.getLogger("disconer.drive")
SCOPES = ["https://www.googleapis.com/auth/drive.file",       # files created by DiscoNER
          "https://www.googleapis.com/auth/drive.readonly"]   # read folders chosen for import
TOKEN_FILE = DATA_DIR / "drive_token.json"
FOLDER_MIME = "application/vnd.google-apps.folder"
IMPORT_MIMES = {"application/pdf": ".pdf", "text/html": ".html", "text/plain": ".txt",
                "application/json": ".json", "application/zip": ".zip",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"}


class DriveStore:
    def __init__(self):
        self.client_secret = os.environ.get("DISCONER_DRIVE_CLIENT_SECRET")
        self.service_account = os.environ.get("DISCONER_DRIVE_SERVICE_ACCOUNT")
        self.root_id = os.environ.get("DISCONER_DRIVE_FOLDER")
        self.enabled = bool(self.service_account or (self.client_secret and TOKEN_FILE.exists()))
        self.last_error = None
        self.last_sync = None
        self._service = None
        self._folders = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive")   # uploads in order, off the request path

    # ------------------------------------------------------------ connection
    def service(self):
        if self._service is None:
            from googleapiclient.discovery import build
            if self.service_account:
                from google.oauth2 import service_account
                creds = service_account.Credentials.from_service_account_file(self.service_account, scopes=SCOPES)
            else:
                from google.auth.transport.requests import Request
                from google.oauth2.credentials import Credentials
                creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
                if not creds.valid and creds.refresh_token:
                    creds.refresh(Request())
                    TOKEN_FILE.write_text(creds.to_json())
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def folder(self, name=None):
        """Id of DiscoNER's root folder, or of one of its subfolders (created when missing)."""
        with self._lock:
            if not self.root_id:
                self.root_id = self._find_or_create("DiscoNER", None)
            if name is None:
                return self.root_id
            if name not in self._folders:
                self._folders[name] = self._find_or_create(name, self.root_id)
            return self._folders[name]

    def _find_or_create(self, name, parent):
        svc = self.service()
        q = f"name = '{name}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        if parent:
            q += f" and '{parent}' in parents"
        found = svc.files().list(q=q, fields="files(id)", supportsAllDrives=True,
                                 includeItemsFromAllDrives=True).execute().get("files", [])
        if found:
            return found[0]["id"]
        body = {"name": name, "mimeType": FOLDER_MIME, **({"parents": [parent]} if parent else {})}
        return svc.files().create(body=body, fields="id", supportsAllDrives=True).execute()["id"]

    # ------------------------------------------------------------ operations
    def upload(self, name, data: bytes, mime, subfolder, file_id=None):
        """Create the file, or replace its content when file_id is given. Returns the file id."""
        from googleapiclient.http import MediaIoBaseUpload
        media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime, resumable=len(data) > 5 * 1024 * 1024)
        files = self.service().files()
        if file_id:
            try:
                return files.update(fileId=file_id, media_body=media, fields="id", supportsAllDrives=True).execute()["id"]
            except Exception as err:   # deleted on Drive by someone: create a new one
                log.warning("update of %s failed (%s), creating a new file", file_id, err)
        body = {"name": name, "parents": [self.folder(subfolder)]}
        return files.create(body=body, media_body=media, fields="id", supportsAllDrives=True).execute()["id"]

    def list_folder(self, folder_id):
        files, token = [], None
        while True:
            resp = self.service().files().list(
                q=f"'{folder_id}' in parents and trashed = false", pageToken=token, pageSize=1000,
                fields="nextPageToken, files(id, name, mimeType, size)",
                supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
            files += resp.get("files", [])
            token = resp.get("nextPageToken")
            if not token:
                return files

    def download(self, file_id):
        from googleapiclient.http import MediaIoBaseDownload
        buf = io.BytesIO()
        request = self.service().files().get_media(fileId=file_id, supportsAllDrives=True)
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()

    # ------------------------------------------------------------ background jobs
    def submit(self, fn, *args, on_done=None):
        """Run a Drive call in the background; errors are recorded, never raised to the user."""
        if not self.enabled:
            return None

        def job():
            try:
                result = fn(*args)
                self.last_sync, self.last_error = datetime.now(timezone.utc).isoformat(), None
                if on_done:
                    on_done(result)
                return result
            except Exception as err:
                self.last_error = f"{err.__class__.__name__}: {err}"
                log.error("Drive job failed: %s", self.last_error)
        return self._pool.submit(job)

    def wait(self):
        """Block until queued uploads are done (used by tests and before backups)."""
        self._pool.submit(lambda: None).result()

    def status(self):
        mode = "service account" if self.service_account else ("OAuth" if self.client_secret else None)
        hint = None
        if not self.enabled:
            hint = ("run `python -m backend.drive_auth` once to authorise Drive"
                    if self.client_secret else "set DISCONER_DRIVE_CLIENT_SECRET to enable Google Drive")
        return {"enabled": self.enabled, "mode": mode, "folder_id": self.root_id,
                "last_sync": self.last_sync, "last_error": self.last_error, "hint": hint}


drive = DriveStore()
