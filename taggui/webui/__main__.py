import argparse
import os
import secrets
from pathlib import Path

import uvicorn
from pydantic import BaseModel, Field, ValidationError

REPO = Path(__file__).resolve().parents[2]
DEFAULT_HF_HOME = Path('D:/hf_cache')


class Config(BaseModel, extra='forbid'):
    allowed_roots: list[Path] = Field(default_factory=list)
    host: str = '0.0.0.0'
    port: int = Field(default=7870, ge=1, le=65535)
    auth_token: str = ''
    hf_home: Path | None = None
    offline: bool = False


def load_config(path: Path) -> Config:
    try:
        return Config.model_validate_json(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return Config()


def configure_hugging_face(config: Config, config_dir: Path):
    if config.hf_home is not None:
        os.environ['HF_HOME'] = str(config_dir / config.hf_home)
    elif 'HF_HOME' not in os.environ and DEFAULT_HF_HOME.is_dir():
        os.environ['HF_HOME'] = str(DEFAULT_HF_HOME)
    if config.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'


def main():
    parser = argparse.ArgumentParser(description='Start the TagGUI WebUI.')
    parser.add_argument('--config', type=Path, default=REPO / 'webui_config.json')
    parser.add_argument('--host', help='Bind address, including a Tailscale IP.')
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        values = config.model_dump()
        for name in ('host', 'port'):
            if getattr(args, name) is not None:
                values[name] = getattr(args, name)
        config = Config.model_validate(values)
        configure_hugging_face(config, args.config.absolute().parent)

        # Set the environment before importing the app or any model dependencies.
        from .app import create_app
        from .files import DatasetFiles, FolderTimeout
        from .folders import fixed_drive_paths, folder_io

        use_fixed_drives = not config.allowed_roots
        roots = (fixed_drive_paths() if use_fixed_drives else
                 [args.config.parent / path for path in config.allowed_roots])
        try:
            files = folder_io(lambda _deadline: DatasetFiles(
                roots, REPO / '.webui-cache', fixed_drives=use_fixed_drives,
            ))
        except FolderTimeout:
            parser.error('The WebUI storage did not answer in time. Check the allowed roots.')
        token = os.environ.get('TAGGUI_WEBUI_TOKEN') or config.auth_token
        generated = not token
        token = token or secrets.token_urlsafe(32)
        app = create_app(files, token)
    except ValidationError:
        parser.error('Invalid WebUI config. Check the example and port range.')
    except FileNotFoundError:
        parser.error('Check that the configured directories exist.')
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if generated:
        print(f'TagGUI WebUI access token: {token}', flush=True)
    uvicorn.run(app, host=config.host, port=config.port, access_log=False,
                workers=1, forwarded_allow_ips='127.0.0.1,::1')


if __name__ == '__main__':
    main()
