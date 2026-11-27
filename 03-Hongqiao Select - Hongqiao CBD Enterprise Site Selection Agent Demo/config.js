/**
 * 站点统一配置（浏览器与 Node.js 共用）
 * 部署到云服务器时只需修改 PUBLIC_BASE_URL。
 */
(function (root) {
  'use strict';

  var config = {
    // 公网访问地址（注意：末尾不要带斜杠）
    PUBLIC_BASE_URL: 'http://39.96.77.36:3000',

    // 默认语言与语言路径
    DEFAULT_LANG: 'en',
    LANG_PATHS: {
      zh: '/zh',
      en: '/en'
    },

    // 本地监听端口（通常由部署环境通过 PORT 环境变量覆盖）
    PORT: 3000
  };

  if (typeof module === 'object' && module.exports) {
    module.exports = config;
  }
  if (root) {
    root.SITE_CONFIG = config;
  }
})(typeof window !== 'undefined' ? window : globalThis);
