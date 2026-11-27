import argparse
import os
import secrets
from pathlib import Path

import uvicorn
from pydantic import BaseModel, Field, ValidationError

from .app import create_app
from .files import DatasetFiles


REPO = Path(__file__).resolve().parents[2]


class Config(BaseModel, extra='forbid'):
    allowed_roots: list[Path] = Field(default_factory=list)
    host: str = '0.0.0.0'
    port: int = Field(default=7870, ge=1, le=65535)
    auth_token: str = ''


def main():
    parser = argparse.ArgumentParser(description='Start the TagGUI WebUI.')
    parser.add_argument('--config', type=Path, default=REPO / 'webui_config.json')
    parser.add_argument('--host', help='Bind address, including a Tailscale IP.')
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    try:
        config = Config.model_validate_json(args.config.read_text(encoding='utf-8-sig'))
        values = config.model_dump()
        for name in ('host', 'port'):
            if getattr(args, name) is not None:
                values[name] = getattr(args, name)
        config = Config.model_validate(values)
        if not config.allowed_roots:
            raise ValueError('Set allowed_roots in the WebUI config.')
        files = DatasetFiles(
            [args.config.parent / path for path in config.allowed_roots],
            REPO / '.webui-cache',
        )
        token = os.environ.get('TAGGUI_WEBUI_TOKEN') or config.auth_token
        generated = not token
        token = token or secrets.token_urlsafe(32)
        app = create_app(files, token)
    except ValidationError:
        parser.error('Invalid WebUI config. Check the example and port range.')
    except FileNotFoundError:
        parser.error('Create webui_config.json from the example and set allowed_roots, '
                     'or check that the configured directories exist.')
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # Reuse installed model files. Set this before a model imports HF libraries.
    os.environ['HF_HUB_OFFLINE'] = '1'
    if generated:
        print(f'TagGUI WebUI access token: {token}', flush=True)
    uvicorn.run(app, host=config.host, port=config.port, access_log=False,
                workers=1, forwarded_allow_ips='127.0.0.1,::1')


if __name__ == '__main__':
    main()
