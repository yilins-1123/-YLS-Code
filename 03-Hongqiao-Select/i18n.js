/**
 * 轻量中英双语层
 * 依赖：config.js（定义 window.SITE_CONFIG）、i18n-dict.js（定义 window.I18N_DICT）
 * 语言由路径决定：/en → 英文，其余 → 中文
 */
(function (window, document) {
  'use strict';

  var config = window.SITE_CONFIG || {
    LANG_PATHS: { zh: '/zh', en: '/en' }
  };
  var DICT = window.I18N_DICT || {};
  var lang = (/^\/en(\/|$)/.test(window.location.pathname) || /[?&]lang=en(?:&|$)/.test(window.location.search)) ? 'en' : 'zh';

  // 长词条优先，避免短词把长句拆坏
  var keys = Object.keys(DICT).filter(function (k) {
    return typeof DICT[k] === 'string' && DICT[k] !== k;
  }).sort(function (a, b) {
    return b.length - a.length;
  });

  function tr(text) {
    if (typeof text !== 'string' || !text) return text;
    if (lang === 'zh') return text;
    if (Object.prototype.hasOwnProperty.call(DICT, text)) return DICT[text];
    if (!/[\u4e00-\u9fff]/.test(text)) return text;

    var result = text;
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      // 单字只在完全匹配时替换，避免误伤普通文本
      if (k.length < 2 && result !== k) continue;
      if (result.indexOf(k) !== -1) {
        result = result.split(k).join(DICT[k]);
      }
    }
    return result;
  }

  var ATTRS = ['placeholder', 'title', 'alt', 'aria-label', 'value'];

  function translateElement(el) {
    if (!el || el.nodeType !== 1) return;
    if (el.id === 'lang-switch' || el.__i18nDone) return;
    for (var i = 0; i < ATTRS.length; i++) {
      var name = ATTRS[i];
      var value = el.getAttribute(name);
      if (!value || !/[\u4e00-\u9fff]/.test(value)) continue;
      var translated = tr(value);
      // 只在内容确实变化时写回，否则会触发 MutationObserver 自我循环
      if (translated !== value) el.setAttribute(name, translated);
    }
    el.__i18nDone = true;
  }

  function translateTextNode(node) {
    if (!node || node.nodeType !== 3) return;
    if (node.__i18nDone || !/[\u4e00-\u9fff]/.test(node.nodeValue)) return;
    var parent = node.parentElement;
    if (parent && (parent.tagName === 'SCRIPT' || parent.tagName === 'STYLE' || parent.tagName === 'NOSCRIPT')) return;
    if (parent && parent.id === 'lang-switch') return;
    var translated = tr(node.nodeValue);
    if (translated !== node.nodeValue) node.nodeValue = translated;
    node.__i18nDone = true;
  }

  function translateTree(root) {
    if (!root) return;
    if (root.nodeType === 3) {
      translateTextNode(root);
      return;
    }
    if (root.nodeType !== 1) return;

    if (root.querySelectorAll) {
      var elements = root.querySelectorAll('*');
      for (var i = 0; i < elements.length; i++) translateElement(elements[i]);
    }
    translateElement(root);

    var walker = document.createTreeWalker(root, window.NodeFilter.SHOW_TEXT, {
      acceptNode: function (node) {
        var parent = node.parentElement;
        if (parent && /^(SCRIPT|STYLE|NOSCRIPT)$/.test(parent.tagName)) {
          return window.NodeFilter.FILTER_REJECT;
        }
        return node.nodeValue && /[\u4e00-\u9fff]/.test(node.nodeValue)
          ? window.NodeFilter.FILTER_ACCEPT
          : window.NodeFilter.FILTER_REJECT;
      }
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (var j = 0; j < nodes.length; j++) translateTextNode(nodes[j]);
  }

  function switchLang() {
    var target = lang === 'en' ? config.LANG_PATHS.zh : config.LANG_PATHS.en;
    window.location.href = target;
  }

  function ensureLangButton() {
    var btn = document.getElementById('lang-switch');
    if (!btn) {
      btn = document.createElement('button');
      btn.id = 'lang-switch';
      btn.type = 'button';
      btn.className = 'lang-switch';
      document.body.appendChild(btn);
    }
    btn.textContent = lang === 'en' ? '中文' : 'English';
    btn.setAttribute('title', lang === 'en' ? 'Switch to Chinese' : 'Switch to English');
    btn.onclick = switchLang;
  }

  function apply() {
    document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
    document.title = tr(document.title);
    ensureLangButton();

    // 英文状态下，让站内文档链接保持英文
    if (lang === 'en') {
      var links = document.querySelectorAll('a[href*="hongqiao-cot-design"]');
      for (var i = 0; i < links.length; i++) {
        var href = links[i].getAttribute('href');
        if (href && href.indexOf('lang=en') === -1) {
          links[i].setAttribute('href', href + (href.indexOf('?') === -1 ? '?' : '&') + 'lang=en');
        }
      }
    }
    translateTree(document.body);
  }

  // 动态插入的内容（聊天消息、弹窗、地图详情）也需要翻译
  var translating = false;
  function observe() {
    if (window.I18N_NO_OBSERVER) return;
    if (!window.MutationObserver) return;
    var observer = new window.MutationObserver(function (mutations) {
      if (translating) return;
      translating = true;
      for (var i = 0; i < mutations.length; i++) {
        var m = mutations[i];
        if (m.type === 'childList') {
          for (var j = 0; j < m.addedNodes.length; j++) translateTree(m.addedNodes[j]);
        } else if (m.type === 'characterData') {
          translateTextNode(m.target);
        } else if (m.type === 'attributes') {
          translateElement(m.target);
        }
      }
      translating = false;
    });
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
      attributeFilter: ATTRS
    });
  }

  window.I18N = {
    lang: lang,
    tr: tr,
    apply: apply,
    switchLang: switchLang
  };
  window.tr = tr;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () {
      apply();
      observe();
    });
  } else {
    apply();
    observe();
  }
})(window, document);
