import os
import json
import asyncio
import time
from typing import Any, Optional, List, Dict
from datetime import datetime
from enum import Enum
import base64
import re

# Для работы с браузером
from playwright.async_api import async_playwright, Page, Browser, BrowserContext, Keyboard
import hashlib

# OpenAI Agents
from agents import Agent, Runner
from agents.tools import Tool



class ActionResult:
    """Результат одного действия"""
    def __init__(self, action: str, success: bool, result: Any = None, error: str = None, screenshot: str = None):
        self.action = action
        self.success = success
        self.result = result
        self.error = error
        self.screenshot = screenshot
        self.extracted_content = result
        self.output = result
        self.text = str(result) if result else None
        self.long_term_memory = result


class History:
    
    def __init__(self):
        self._action_names = []
        self._extracted_content = []
        self._errors = []
        self._model_actions = []
        self._model_outputs = []
        self._screenshot_paths = []
        self._screenshots = []
        self._action_results = []
        self._action_history = []
        self._last_action = None
        self._final_result = None
        self._is_done = False
        self._is_successful = False
        self._has_errors = False
        self._model_thoughts = []
        self._start_time = time.time()
    
    def add_action(self, action_name: str, result: Any = None, error: str = None, 
                   screenshot: str = None, model_output: str = None, model_thought: str = None):
        """Добавить действие в историю"""
        self._action_names.append(action_name)
        
        if result:
            self._extracted_content.append(result)
        else:
            self._extracted_content.append(None)
        
        if error:
            self._errors.append(error)
            self._has_errors = True
        
        if model_output:
            self._model_outputs.append(model_output)
        
        if screenshot:
            self._screenshots.append(screenshot)
        
        if model_thought:
            self._model_thoughts.append(model_thought)
        
        action_result = ActionResult(action_name, not bool(error), result, error, screenshot)
        self._action_results.append(action_result)
        self._action_history.append({
            "action": action_name,
            "result": result,
            "error": error,
            "timestamp": datetime.now().isoformat()
        })
        
        self._last_action = action_name
        self._model_actions.append(action_name)
    
    # ==================== МЕТОДЫ ДЛЯ СОВМЕСТИМОСТИ ====================
    
    def action_names(self) -> List[str]:
        """Все имена действий"""
        return self._action_names
    
    def extracted_content(self) -> List[Any]:
        """Извлеченный контент"""
        return self._extracted_content
    
    def errors(self) -> List[str]:
        """Список ошибок"""
        return self._errors
    
    def model_actions(self) -> List[str]:
        """Действия модели"""
        return self._model_actions
    
    def model_outputs(self) -> List[str]:
        """Выходы модели"""
        return self._model_outputs
    
    def last_action(self) -> Optional[str]:
        """Последнее действие"""
        return self._last_action
    
    def screenshot_paths(self) -> List[str]:
        """Пути к скриншотам"""
        return self._screenshot_paths
    
    def screenshots(self) -> List[str]:
        """Скриншоты (base64)"""
        return self._screenshots
    
    def action_results(self) -> List[ActionResult]:
        """Результаты действий"""
        return self._action_results
    
    def action_history(self) -> List[dict]:
        """История действий"""
        return self._action_history
    
    def number_of_steps(self) -> int:
        """Количество шагов"""
        return len(self._action_names)
    
    def total_duration_seconds(self) -> float:
        """Общая длительность в секундах"""
        return time.time() - self._start_time
    
    def final_result(self) -> Optional[str]:
        """Финальный результат"""
        return self._final_result
    
    def is_done(self) -> bool:
        """Завершено ли"""
        return self._is_done
    
    def is_successful(self) -> bool:
        """Успешно ли"""
        return self._is_successful
    
    def has_errors(self) -> bool:
        """Есть ли ошибки"""
        return self._has_errors
    
    def model_thoughts(self) -> List[str]:
        """Мысли модели"""
        return self._model_thoughts
    
    def set_final_result(self, result: str):
        """Установить финальный результат"""
        self._final_result = result
    
    def set_done(self, done: bool):
        """Установить статус завершения"""
        self._is_done = done
    
    def set_successful(self, success: bool):
        """Установить статус успеха"""
        self._is_successful = success


# ==================== HELPER FUNCTIONS ====================

def safe_call(obj, method_name: str) -> Any:
    """Безопасный вызов метода объекта"""
    try:
        if hasattr(obj, method_name) and callable(getattr(obj, method_name)):
            return getattr(obj, method_name)()
        return None
    except Exception:
        return None


def safe_attr(obj, attr_name: str) -> Any:
    """Безопасное получение атрибута"""
    try:
        return getattr(obj, attr_name, None)
    except Exception:
        return None


def short(text: Any, max_len: int = 100) -> str:
    """Укоротить текст"""
    if not text:
        return ""
    
    text_str = str(text)
    if len(text_str) > max_len:
        return text_str[:max_len] + "..."
    return text_str


def print_history_using_methods(history: History):
    """
    Использует методы history.*() для вывода результатов.
    """
    if not history:
        print("Нет истории.")
        return

    # Попытки получения структур через доступные методы
    action_names = safe_call(history, "action_names") or []
    extracted = safe_call(history, "extracted_content") or []
    errors = safe_call(history, "errors") or []
    model_actions = safe_call(history, "model_actions") or []
    model_outputs = safe_call(history, "model_outputs") or []
    last_action = safe_call(history, "last_action")
    screenshot_paths = safe_call(history, "screenshot_paths") or []
    screenshots = safe_call(history, "screenshots") or []
    action_results = safe_call(history, "action_results") or []
    action_history = safe_call(history, "action_history") or []
    number_of_steps = safe_call(history, "number_of_steps")
    total_seconds = safe_call(history, "total_duration_seconds")

    # Определяем количество шагов
    lengths = []
    if isinstance(action_names, (list, tuple)):
        lengths.append(len(action_names))
    if isinstance(extracted, (list, tuple)):
        lengths.append(len(extracted))
    if isinstance(errors, (list, tuple)):
        lengths.append(len(errors))
    if isinstance(model_actions, (list, tuple)):
        lengths.append(len(model_actions))
    if isinstance(action_results, (list, tuple)):
        lengths.append(len(action_results))
    if isinstance(action_history, (list, tuple)):
        lengths.append(len(action_history))
    
    if number_of_steps:
        try:
            nsteps = int(number_of_steps)
        except Exception:
            nsteps = max(lengths) if lengths else 0
    else:
        nsteps = max(lengths) if lengths else 0

    # Если шагов 0, пытаемся инферировать
    if nsteps == 0:
        if last_action:
            nsteps = 1
        elif extracted:
            nsteps = len(extracted)
        else:
            nsteps = 0

    print("\n" + "="*70)
    print("=== 📋 Шаги агента ===")
    print("="*70)
    
    for i in range(nsteps):
        an = action_names[i] if i < len(action_names) else None

        # Получаем результат
        res = None
        if i < len(extracted) and extracted[i] is not None:
            res = extracted[i]
        elif i < len(action_results):
            ar = action_results[i]
            res = safe_attr(ar, "extracted_content") or safe_attr(ar, "long_term_memory") or \
                  safe_attr(ar, "output") or safe_attr(ar, "text")
        elif i < len(model_outputs):
            mo = model_outputs[i]
            res = mo

        err = errors[i] if i < len(errors) else None
        scr = screenshot_paths[i] if i < len(screenshot_paths) else None
        pic = screenshots[i] if i < len(screenshots) else None

        # Форматируем вывод
        action_label = short(an) or f"<action_{i+1}>"
        result_label = short(res) if res else ""

        print(f"\n✅ Step {i+1}: {action_label}")
        if result_label:
            print(f"   Result: {result_label}")
        
        if err:
            err_label = short(err)
            print(f"   ❌ Error: {err_label}")
        
        if scr:
            print(f"   📸 Screenshot path: {scr}")
        elif pic:
            pic_info = f"(base64, {len(pic)} chars)" if isinstance(pic, str) else "(binary)"
            print(f"   📸 Screenshot: {pic_info}")

    # Финальный итог
    print("\n" + "="*70)
    print("=== 📊 Итог ===")
    print("="*70)
    
    final = safe_call(history, "final_result")
    done = safe_call(history, "is_done")
    success = safe_call(history, "is_successful")
    has_err = safe_call(history, "has_errors")
    thoughts = safe_call(history, "model_thoughts")

    if final:
        print(f"📝 Final result: {short(final, 150)}")
    
    if done is True:
        print("✅ Status: is_done = True")
    elif done is False:
        print("❌ Status: is_done = False")
    elif success is True:
        print("✅ Status: is_successful = True")
    elif success is False:
        print("❌ Status: is_successful = False")

    if has_err:
        print(f"⚠️  Has errors: {has_err}")
    
    if number_of_steps is not None:
        print(f"📊 Number of steps: {number_of_steps}")
    else:
        print(f"📊 Number of steps (inferred): {nsteps}")
    
    if total_seconds is not None:
        print(f"⏱️  Total duration: {total_seconds:.2f}s")
    
    print("="*70 + "\n")


# ==================== BROWSER MANAGER ====================

class BrowserManager:
    """Менеджер браузера - Singleton"""
    
    _instance = None
    _lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.browser = None
            cls._instance.context = None
            cls._instance.page = None
            cls._instance.playwright = None
        return cls._instance
    
    async def initialize(self) -> Page:
        """Инициализация браузера"""
        if self.page is not None:
            return self.page
        
        async with self._lock:
            if self.page is not None:
                return self.page
            
            self.playwright = await async_playwright().start()
            self.browser = await self.playwright.chromium.launch(headless=False)
            self.context = await self.browser.new_context()
            self.page = await self.context.new_page()
            
            print("✅ Браузер инициализирован")
            return self.page
    
    async def close(self):
        """Закрытие браузера"""
        if self.page:
            await self.page.close()
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
        
        self.page = None
        self.context = None
        self.browser = None
        self.playwright = None
        print("✅ Браузер закрыт")



class BrowserTools:
    """Полный набор функций для работы с браузером"""
    
    def __init__(self, history: History):
        self.manager = BrowserManager()
        self.history = history
    
    async def _get_page(self) -> Page:
        """Получить страницу"""
        page = self.manager.page
        if page is None:
            page = await self.manager.initialize()
        return page
    
    # ==================== НАВИГАЦИЯ ====================
    
    async def navigate(self, url: str) -> dict:
        """Перейти на URL"""
        try:
            page = await self._get_page()
            
            # Добавить https если нет
            if not url.startswith(('http://', 'https://', 'file://')):
                url = 'https://' + url
            
            await page.goto(url, wait_until="networkidle", timeout=30000)
            
            result = {
                "success": True,
                "url": url,
                "current_url": page.url,
                "title": await page.title()
            }
            
            self.history.add_action(f"navigate({url})", result)
            return result
        except Exception as e:
            error_msg = str(e)
            self.history.add_action("navigate", error=error_msg)
            return {"success": False, "error": error_msg}
    
    async def go_back(self) -> dict:
        """Вернуться назад"""
        try:
            page = await self._get_page()
            await page.go_back()
            await asyncio.sleep(1)
            
            result = {
                "success": True,
                "current_url": page.url,
                "title": await page.title()
            }
            
            self.history.add_action("go_back()", result)
            return result
        except Exception as e:
            self.history.add_action("go_back", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def go_forward(self) -> dict:
        """Вернуться вперед"""
        try:
            page = await self._get_page()
            await page.go_forward()
            await asyncio.sleep(1)
            
            result = {
                "success": True,
                "current_url": page.url,
                "title": await page.title()
            }
            
            self.history.add_action("go_forward()", result)
            return result
        except Exception as e:
            self.history.add_action("go_forward", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def reload(self) -> dict:
        """Перезагрузить страницу"""
        try:
            page = await self._get_page()
            await page.reload(wait_until="networkidle")
            
            result = {
                "success": True,
                "url": page.url
            }
            
            self.history.add_action("reload()", result)
            return result
        except Exception as e:
            self.history.add_action("reload", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== КЛИКИ И ВЗАИМОДЕЙСТВИЕ ====================
    
    async def click(self, selector: str) -> dict:
        """Клик по элементу"""
        try:
            page = await self._get_page()
            await page.click(selector)
            await asyncio.sleep(0.5)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"click({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"click({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def double_click(self, selector: str) -> dict:
        """Двойной клик"""
        try:
            page = await self._get_page()
            await page.dblclick(selector)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"double_click({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"double_click({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def right_click(self, selector: str) -> dict:
        """Правый клик"""
        try:
            page = await self._get_page()
            await page.click(selector, button="right")
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"right_click({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"right_click({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def hover(self, selector: str) -> dict:
        """Навести мышку"""
        try:
            page = await self._get_page()
            await page.hover(selector)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"hover({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"hover({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== РАБОТА С ФОРМАМИ ====================
    
    async def fill(self, selector: str, text: str, clear: bool = True) -> dict:
        """Заполнить поле"""
        try:
            page = await self._get_page()
            
            if clear:
                await page.fill(selector, "")
            
            await page.fill(selector, text)
            
            result = {"success": True, "selector": selector, "text_length": len(text)}
            self.history.add_action(f"fill({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"fill({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def type_text(self, selector: str, text: str, delay: int = 50) -> dict:
        """Печатать текст с задержкой"""
        try:
            page = await self._get_page()
            await page.type(selector, text, delay=delay)
            
            result = {"success": True, "selector": selector, "text_length": len(text)}
            self.history.add_action(f"type_text({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"type_text({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def select(self, selector: str, value: str) -> dict:
        """Выбрать значение из select"""
        try:
            page = await self._get_page()
            await page.select_option(selector, value)
            
            result = {"success": True, "selector": selector, "value": value}
            self.history.add_action(f"select({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"select({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def check(self, selector: str) -> dict:
        """Отметить checkbox"""
        try:
            page = await self._get_page()
            await page.check(selector)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"check({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"check({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def uncheck(self, selector: str) -> dict:
        """Отменить checkbox"""
        try:
            page = await self._get_page()
            await page.uncheck(selector)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"uncheck({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"uncheck({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== КЛАВИАТУРА ====================
    
    async def press(self, key: str) -> dict:
        """Нажать клавишу"""
        try:
            page = await self._get_page()
            await page.press("body", key)
            
            result = {"success": True, "key": key}
            self.history.add_action(f"press({key})", result)
            return result
        except Exception as e:
            self.history.add_action(f"press({key})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def press_on_element(self, selector: str, key: str) -> dict:
        """Нажать клавишу на элементе"""
        try:
            page = await self._get_page()
            await page.press(selector, key)
            
            result = {"success": True, "selector": selector, "key": key}
            self.history.add_action(f"press_on_element({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"press_on_element({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== ПОЛУЧЕНИЕ ИНФОРМАЦИИ ====================
    
    async def get_url(self) -> dict:
        """Получить текущий URL"""
        try:
            page = await self._get_page()
            url = page.url
            
            result = {"success": True, "url": url}
            self.history.add_action("get_url()", result)
            return result
        except Exception as e:
            self.history.add_action("get_url", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def get_title(self) -> dict:
        """Получить заголовок страницы"""
        try:
            page = await self._get_page()
            title = await page.title()
            
            result = {"success": True, "title": title}
            self.history.add_action("get_title()", result)
            return result
        except Exception as e:
            self.history.add_action("get_title", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def get_text(self, selector: str = "body") -> dict:
        """Получить текст элемента"""
        try:
            page = await self._get_page()
            
            text = await page.evaluate(f"""
                () => {{
                    const el = document.querySelector('{selector}');
                    return el ? el.innerText : null;
                }}
            """)
            
            result = {"success": True, "text": text}
            self.history.add_action(f"get_text({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"get_text({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def get_attribute(self, selector: str, attribute: str) -> dict:
        """Получить атрибут элемента"""
        try:
            page = await self._get_page()
            
            value = await page.evaluate(f"""
                () => {{
                    const el = document.querySelector('{selector}');
                    return el ? el.getAttribute('{attribute}') : null;
                }}
            """)
            
            result = {"success": True, "attribute": attribute, "value": value}
            self.history.add_action(f"get_attribute({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"get_attribute({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def extract_data(self, selector: str, attribute: str = "innerText") -> dict:
        """Извлечь данные со всех элементов"""
        try:
            page = await self._get_page()
            
            if attribute == "innerText":
                data = await page.evaluate(f"""
                    () => {{
                        const elements = document.querySelectorAll('{selector}');
                        return Array.from(elements).map(el => el.innerText).filter(t => t.trim());
                    }}
                """)
            elif attribute == "href":
                data = await page.evaluate(f"""
                    () => {{
                        const elements = document.querySelectorAll('{selector}');
                        return Array.from(elements).map(el => el.getAttribute('href')).filter(h => h);
                    }}
                """)
            else:
                data = await page.evaluate(f"""
                    () => {{
                        const elements = document.querySelectorAll('{selector}');
                        return Array.from(elements).map(el => el.getAttribute('{attribute}')).filter(v => v);
                    }}
                """)
            
            result = {"success": True, "count": len(data), "data": data}
            self.history.add_action(f"extract_data({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"extract_data({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== СКРИНШОТЫ ====================
    
    async def screenshot(self, full_page: bool = False) -> dict:
        """Снять скриншот"""
        try:
            page = await self._get_page()
            screenshot_bytes = await page.screenshot(full_page=full_page)
            screenshot_b64 = base64.b64encode(screenshot_bytes).decode('utf-8')
            
            result = {
                "success": True,
                "screenshot": f"data:image/png;base64,{screenshot_b64[:100]}...",
                "size": len(screenshot_b64)
            }
            
            self.history.add_action(f"screenshot(full={full_page})", result, screenshot=screenshot_b64)
            return result
        except Exception as e:
            self.history.add_action("screenshot", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== СКРОЛЛ ====================
    
    async def scroll(self, direction: str = "down", amount: int = 3) -> dict:
        """Прокрутить страницу"""
        try:
            page = await self._get_page()
            
            scroll_amount = amount * 100
            
            if direction.lower() == "down":
                await page.evaluate(f"window.scrollBy(0, {scroll_amount})")
            elif direction.lower() == "up":
                await page.evaluate(f"window.scrollBy(0, {-scroll_amount})")
            elif direction.lower() == "top":
                await page.evaluate("window.scrollTo(0, 0)")
            elif direction.lower() == "bottom":
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            
            await asyncio.sleep(0.3)
            
            result = {"success": True, "direction": direction, "amount": amount}
            self.history.add_action(f"scroll({direction})", result)
            return result
        except Exception as e:
            self.history.add_action(f"scroll({direction})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def scroll_into_view(self, selector: str) -> dict:
        """Прокрутить элемент в видимость"""
        try:
            page = await self._get_page()
            
            await page.evaluate(f"""
                () => {{
                    const el = document.querySelector('{selector}');
                    if (el) el.scrollIntoView({{"behavior": "smooth"}});
                }}
            """)
            
            await asyncio.sleep(0.5)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"scroll_into_view({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"scroll_into_view({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== ОЖИДАНИЕ ====================
    
    async def wait(self, seconds: float = 2) -> dict:
        """Ждать"""
        try:
            await asyncio.sleep(seconds)
            result = {"success": True, "seconds": seconds}
            self.history.add_action(f"wait({seconds}s)", result)
            return result
        except Exception as e:
            self.history.add_action("wait", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def wait_for_selector(self, selector: str, timeout: int = 10000) -> dict:
        """Ждать появления элемента"""
        try:
            page = await self._get_page()
            await page.wait_for_selector(selector, timeout=timeout)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"wait_for_selector({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"wait_for_selector({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def wait_for_navigation(self, timeout: int = 10000) -> dict:
        """Ждать навигации"""
        try:
            page = await self._get_page()
            
            async with page.expect_navigation(timeout=timeout):
                pass
            
            result = {"success": True, "url": page.url}
            self.history.add_action("wait_for_navigation()", result)
            return result
        except Exception as e:
            self.history.add_action("wait_for_navigation", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== JAVASCRIPT ====================
    
    async def execute_script(self, script: str) -> dict:
        """Выполнить JavaScript"""
        try:
            page = await self._get_page()
            result_data = await page.evaluate(script)
            
            result = {"success": True, "result": result_data}
            self.history.add_action("execute_script()", result)
            return result
        except Exception as e:
            self.history.add_action("execute_script", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def execute_script_in_browser_context(self, script: str) -> dict:
        """Выполнить скрипт с доступом к контексту"""
        try:
            page = await self._get_page()
            result_data = await page.evaluate(script)
            
            result = {"success": True, "result": result_data}
            self.history.add_action("execute_script_in_browser_context()", result)
            return result
        except Exception as e:
            self.history.add_action("execute_script_in_browser_context", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== ФОКУС И АКТИВАЦИЯ ====================
    
    async def focus(self, selector: str) -> dict:
        """Установить фокус на элемент"""
        try:
            page = await self._get_page()
            await page.focus(selector)
            
            result = {"success": True, "selector": selector}
            self.history.add_action(f"focus({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"focus({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    # ==================== УТИЛИТЫ ====================
    
    async def is_element_visible(self, selector: str) -> dict:
        """Проверить видимость элемента"""
        try:
            page = await self._get_page()
            
            visible = await page.evaluate(f"""
                () => {{
                    const el = document.querySelector('{selector}');
                    if (!el) return false;
                    const style = window.getComputedStyle(el);
                    return style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
                }}
            """)
            
            result = {"success": True, "selector": selector, "visible": visible}
            self.history.add_action(f"is_element_visible({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"is_element_visible({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def element_exists(self, selector: str) -> dict:
        """Проверить существование элемента"""
        try:
            page = await self._get_page()
            
            exists = await page.evaluate(f"""
                () => {{
                    return document.querySelector('{selector}') !== null;
                }}
            """)
            
            result = {"success": True, "selector": selector, "exists": exists}
            self.history.add_action(f"element_exists({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"element_exists({selector})", error=str(e))
            return {"success": False, "error": str(e)}
    
    async def get_element_count(self, selector: str) -> dict:
        """Получить количество элементов"""
        try:
            page = await self._get_page()
            
            count = await page.evaluate(f"""
                () => {{
                    return document.querySelectorAll('{selector}').length;
                }}
            """)
            
            result = {"success": True, "selector": selector, "count": count}
            self.history.add_action(f"get_element_count({selector})", result)
            return result
        except Exception as e:
            self.history.add_action(f"get_element_count({selector})", error=str(e))
            return {"success": False, "error": str(e)}


# ==================== ADAPTER ДЛЯ OPENAI AGENTS ====================

def create_tool_functions(browser_tools: BrowserTools):
    """Создать все инструменты для агента"""
    
    async def navigate_tool(url: str) -> str:
        """Navigate to URL"""
        result = await browser_tools.navigate(url)
        return json.dumps(result, ensure_ascii=False)
    
    async def click_tool(selector: str) -> str:
        """Click element"""
        result = await browser_tools.click(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def fill_tool(selector: str, text: str) -> str:
        """Fill input field"""
        result = await browser_tools.fill(selector, text)
        return json.dumps(result, ensure_ascii=False)
    
    async def type_text_tool(selector: str, text: str, delay: int = 50) -> str:
        """Type text with delay"""
        result = await browser_tools.type_text(selector, text, delay)
        return json.dumps(result, ensure_ascii=False)
    
    async def screenshot_tool(full_page: bool = False) -> str:
        """Take screenshot"""
        result = await browser_tools.screenshot(full_page)
        return json.dumps(result, ensure_ascii=False)
    
    async def scroll_tool(direction: str = "down", amount: int = 3) -> str:
        """Scroll page"""
        result = await browser_tools.scroll(direction, amount)
        return json.dumps(result, ensure_ascii=False)
    
    async def scroll_into_view_tool(selector: str) -> str:
        """Scroll element into view"""
        result = await browser_tools.scroll_into_view(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def get_text_tool(selector: str = "body") -> str:
        """Get element text"""
        result = await browser_tools.get_text(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def extract_data_tool(selector: str, attribute: str = "innerText") -> str:
        """Extract data from elements"""
        result = await browser_tools.extract_data(selector, attribute)
        return json.dumps(result, ensure_ascii=False)
    
    async def execute_script_tool(script: str) -> str:
        """Execute JavaScript"""
        result = await browser_tools.execute_script(script)
        return json.dumps(result, ensure_ascii=False)
    
    async def wait_tool(seconds: float = 2) -> str:
        """Wait"""
        result = await browser_tools.wait(seconds)
        return json.dumps(result, ensure_ascii=False)
    
    async def wait_for_selector_tool(selector: str, timeout: int = 10000) -> str:
        """Wait for selector"""
        result = await browser_tools.wait_for_selector(selector, timeout)
        return json.dumps(result, ensure_ascii=False)
    
    async def press_tool(key: str) -> str:
        """Press key"""
        result = await browser_tools.press(key)
        return json.dumps(result, ensure_ascii=False)
    
    async def get_url_tool() -> str:
        """Get current URL"""
        result = await browser_tools.get_url()
        return json.dumps(result, ensure_ascii=False)
    
    async def get_title_tool() -> str:
        """Get page title"""
        result = await browser_tools.get_title()
        return json.dumps(result, ensure_ascii=False)
    
    async def hover_tool(selector: str) -> str:
        """Hover over element"""
        result = await browser_tools.hover(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def double_click_tool(selector: str) -> str:
        """Double click element"""
        result = await browser_tools.double_click(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def go_back_tool() -> str:
        """Go back"""
        result = await browser_tools.go_back()
        return json.dumps(result, ensure_ascii=False)
    
    async def go_forward_tool() -> str:
        """Go forward"""
        result = await browser_tools.go_forward()
        return json.dumps(result, ensure_ascii=False)
    
    async def reload_tool() -> str:
        """Reload page"""
        result = await browser_tools.reload()
        return json.dumps(result, ensure_ascii=False)
    
    async def check_tool(selector: str) -> str:
        """Check checkbox"""
        result = await browser_tools.check(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def uncheck_tool(selector: str) -> str:
        """Uncheck checkbox"""
        result = await browser_tools.uncheck(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def select_tool(selector: str, value: str) -> str:
        """Select option"""
        result = await browser_tools.select(selector, value)
        return json.dumps(result, ensure_ascii=False)
    
    async def element_exists_tool(selector: str) -> str:
        """Check if element exists"""
        result = await browser_tools.element_exists(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def is_element_visible_tool(selector: str) -> str:
        """Check if element is visible"""
        result = await browser_tools.is_element_visible(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def get_attribute_tool(selector: str, attribute: str) -> str:
        """Get element attribute"""
        result = await browser_tools.get_attribute(selector, attribute)
        return json.dumps(result, ensure_ascii=False)
    
    async def focus_tool(selector: str) -> str:
        """Focus element"""
        result = await browser_tools.focus(selector)
        return json.dumps(result, ensure_ascii=False)
    
    async def get_element_count_tool(selector: str) -> str:
        """Get element count"""
        result = await browser_tools.get_element_count(selector)
        return json.dumps(result, ensure_ascii=False)
    
    return {
        "navigate": navigate_tool,
        "click": click_tool,
        "fill": fill_tool,
        "type_text": type_text_tool,
        "screenshot": screenshot_tool,
        "scroll": scroll_tool,
        "scroll_into_view": scroll_into_view_tool,
        "get_text": get_text_tool,
        "extract_data": extract_data_tool,
        "execute_script": execute_script_tool,
        "wait": wait_tool,
        "wait_for_selector": wait_for_selector_tool,
        "press": press_tool,
        "get_url": get_url_tool,
        "get_title": get_title_tool,
        "hover": hover_tool,
        "double_click": double_click_tool,
        "go_back": go_back_tool,
        "go_forward": go_forward_tool,
        "reload": reload_tool,
        "check": check_tool,
        "uncheck": uncheck_tool,
        "select": select_tool,
        "element_exists": element_exists_tool,
        "is_element_visible": is_element_visible_tool,
        "get_attribute": get_attribute_tool,
        "focus": focus_tool,
        "get_element_count": get_element_count_tool,
    }


# ==================== СОЗДАНИЕ АГЕНТА ====================

def create_browser_agent(tools_dict: dict) -> Agent:
    """Создать агента"""
    
    tools = []
    for name, func in tools_dict.items():
        tool = Tool(
            name=name,
            description=func.__doc__ or f"Execute {name}",
            fn=func
        )
        tools.append(tool)
    
    instructions = """You are a powerful web browser automation agent.
You have 28 tools to interact with websites:
- Navigation: navigate, go_back, go_forward, reload
- Clicking: click, double_click, hover, focus
- Forms: fill, type_text, check, uncheck, select
- Information: get_url, get_title, get_text, get_attribute, extract_data
- Scrolling: scroll, scroll_into_view
- Waiting: wait, wait_for_selector
- Utilities: screenshot, execute_script, element_exists, is_element_visible, get_element_count
- Keyboard: press

Always:
1. Take a screenshot first to understand page state
2. Use appropriate selectors (class names, IDs, XPath if needed)
3. Wait for elements if needed
4. Extract data when requested
5. Report success or errors clearly"""
    
    agent = Agent(
        name="Browser Automation Agent",
        instructions=instructions,
        tools=tools
    )
    
    return agent


# ==================== ГЛАВНЫЙ ЦИКЛ ====================

async def run_agent_loop():
    """Основной цикл - пользователь вводит команды бесконечно"""
    
    print("\n" + "="*80)
    print("="*80)
    print("\n📌 Функции:")
    print("   • 28 инструментов для работы с браузером")
    print("   • Интеллектуальная история с методами history.*()")
    print("   • OpenAI Agents для автоматизации")
    print("\n💡 Команды:")
    print("   • Любая задача на русском или английском")
    print("   • 'exit' или 'quit' - выход")
    print("   • 'help' - справка по инструментам")
    print("\n" + "="*80 + "\n")
    
    # Инициализация браузера один раз
    print("🔄 Инициализация браузера...")
    browser_manager = BrowserManager()
    await browser_manager.initialize()
    print("✅ Готово к работе!\n")
    
    # Главный цикл
    while True:
        try:
            task = input("\n👤 Введите команду: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 До свидания!")
            await browser_manager.close()
            break

        if not task:
            continue
        
        if task.lower() in ("exit", "quit", "q"):
            print("👋 До свидания!")
            await browser_manager.close()
            break
        
        if task.lower() == "help":
            print("\n" + "="*80)
            print("📚 ДОСТУПНЫЕ ИНСТРУМЕНТЫ (28 функций):")
            print("="*80)
            print("""
НАВИГАЦИЯ:
  navigate(url)              - Перейти на URL
  go_back()                  - Назад
  go_forward()               - Вперед
  reload()                   - Перезагрузить

КЛИКИ И ВЗАИМОДЕЙСТВИЕ:
  click(selector)            - Клик
  double_click(selector)     - Двойной клик
  hover(selector)            - Навести мышку
  focus(selector)            - Установить фокус

РАБОТА С ФОРМАМИ:
  fill(selector, text)       - Заполнить поле
  type_text(selector, text)  - Печатать текст
  select(selector, value)    - Выбрать значение
  check(selector)            - Отметить checkbox
  uncheck(selector)          - Отменить checkbox

ПОЛУЧЕНИЕ ИНФОРМАЦИИ:
  get_url()                  - Получить URL
  get_title()                - Получить заголовок
  get_text(selector)         - Получить текст
  get_attribute(selector)    - Получить атрибут
  extract_data(selector)     - Извлечь данные со всех элементов

ПРОКРУТКА:
  scroll(direction, amount)  - Прокрутить (down/up/top/bottom)
  scroll_into_view(selector) - Прокрутить элемент в видимость

ОЖИДАНИЕ:
  wait(seconds)              - Ждать
  wait_for_selector(selector) - Ждать элемента

СКРИНШОТЫ И СКРИПТЫ:
  screenshot(full_page)      - Снять скриншот
  execute_script(script)     - Выполнить JavaScript

ПРОВЕРКИ:
  element_exists(selector)   - Элемент существует?
  is_element_visible(selector) - Элемент видим?
  get_element_count(selector) - Количество элементов

КЛАВИАТУРА:
  press(key)                 - Нажать клавишу (Enter, Escape, Tab, etc)
            """)
            print("="*80 + "\n")
            continue

        # Создаем историю для этого таска
        history = History()
        
        # Создаем инструменты
        browser_tools = BrowserTools(history)
        
        # Создание агента
        tools_dict = create_tool_functions(browser_tools)
        agent = create_browser_agent(tools_dict)
        
        try:
            print(f"\n🤖 Обработка: {task[:60]}{'...' if len(task) > 60 else ''}")
            
            # Запуск агента
            result = await Runner.run_async(agent, task)
            
            # Установка финального результата
            if result and hasattr(result, 'final_output'):
                history.set_final_result(result.final_output)
                history.set_done(True)
                history.set_successful(True)
            
            # ПЕЧАТЬ ИСТОРИИ С МЕТОДАМИ
            print_history_using_methods(history)
        
        except Exception as e:
            print(f"\n❌ Ошибка: {e}")


# ==================== ТОЧКА ВХОДА ====================

if __name__ == "__main__":
    # Проверка API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY не установлен!")
        print("Установить: export OPENAI_API_KEY=sk-your-key-here")
        exit(1)
    
    # Запуск
    asyncio.run(run_agent_loop())
