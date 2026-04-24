import yaml
import os

class Config:
    def __init__(self, config_path="application.yaml"):
        self.config_path = config_path
        self._config_data = self._load_yaml()

    def _load_yaml(self) -> dict:
        """ 读取并解析 YAML 文件 """
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"找不到配置文件: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            # 注意：强烈建议使用 safe_load 而不是 load，防止代码注入风险
            return yaml.safe_load(f)

    def get(self, *keys, default=None):
        """
        按层级安全获取配置。
        用法: config.get('llm', 'aliyun', 'api_key')
        """
        data = self._config_data
        for key in keys:
            if isinstance(data, dict) and key in data:
                data = data[key]
            else:
                return default
        return data

# 实例化一个全局单例供其他文件引用
app_config = Config()