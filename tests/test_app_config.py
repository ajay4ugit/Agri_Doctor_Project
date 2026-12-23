import os
import unittest
from unittest.mock import Mock, patch

import app_config
from streamlit.errors import StreamlitSecretNotFoundError


class ConfigValueTests(unittest.TestCase):
    def test_environment_value_takes_precedence_over_streamlit_secret(self) -> None:
        with patch.dict(os.environ, {"WATSONX_API_KEY": " environment-key "}):
            with patch.object(
                app_config.st,
                "secrets",
                {"WATSONX_API_KEY": "cloud-key"},
            ):
                value = app_config.get_config_value("WATSONX_API_KEY")

        self.assertEqual(value, "environment-key")

    def test_reads_streamlit_cloud_secret(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(
                app_config.st,
                "secrets",
                {"WATSONX_PROJECT_ID": " cloud-project "},
            ):
                value = app_config.get_config_value("WATSONX_PROJECT_ID")

        self.assertEqual(value, "cloud-project")

    def test_blank_environment_value_does_not_mask_streamlit_secret(self) -> None:
        with patch.dict(os.environ, {"WATSONX_API_KEY": "  "}, clear=True):
            with patch.object(
                app_config.st,
                "secrets",
                {"WATSONX_API_KEY": "cloud-key"},
            ):
                value = app_config.get_config_value("WATSONX_API_KEY")

        self.assertEqual(value, "cloud-key")

    def test_missing_local_secrets_uses_default(self) -> None:
        secrets = Mock()
        secrets.get.side_effect = StreamlitSecretNotFoundError("No secrets file")
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(app_config.st, "secrets", secrets):
                value = app_config.get_config_value("WATSONX_MODEL_ID", "default-model")

        self.assertEqual(value, "default-model")
