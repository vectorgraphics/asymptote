#include "common.h"
#include "vm.h"
#include "array.h"

#ifdef HAVE_LIBGLFW

#include "renderBase.h"
#include "glfw.h"
#include "settings.h"
#include "fpu.h"

using settings::getSetting;
using vm::read;

void exitHandler(int);

namespace camp
{

// Static GLFW callback wrappers that delegate to RenderCallbacks interface.
// These run inside GLFW, which masks traps around them; Asymptote's own code
// should follow the current mask policy instead (#667).
static void onMouseButton(GLFWwindow* window, int button, int action, int mods)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onMouseButton(button, action, mods);
  }
}

static void onFramebufferResize(GLFWwindow* window, int width, int height)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onFramebufferResize(width, height);
  }
}

static void onScroll(GLFWwindow* window, double xoffset, double yoffset)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onScroll(xoffset, yoffset);
  }
}

static void onCursorPos(GLFWwindow* window, double xpos, double ypos)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onCursorPos(xpos, ypos);
  }
}

static void onKey(GLFWwindow* window, int key, int scancode, int action, int mods)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onKey(key, scancode, action, mods);
  }
}

static void onWindowFocus(GLFWwindow* window, int focused)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onWindowFocus(focused);
  }
}

static void onClose(GLFWwindow* window)
{
  auto callbacks = glfwGetCallbacks(window);
  if (callbacks) {
    fpu_scope scope(settings::trap());
    callbacks->onClose();
  }
}

GLFWwindow* glfwCreateRenderWindow(int width, int height, const std::string& title,
                                   RenderCallbacks* callbacks)
{
  if(vulkan) {
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  } else {
    glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
#ifdef __APPLE__
    // On macOS, OpenGL 3.2+ requires core profile and forward-compat hints.
    // Without these, glfwCreateWindow returns NULL on Intel Macs with
    // AMD/Intel integrated graphics
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif
    glfwWindowHint(GLFW_SRGB_CAPABLE, GLFW_TRUE);
  }
  glfwWindowHint(GLFW_FOCUSED, GLFW_FALSE);
  glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

  fpu_scope scope(false);
  auto window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);

  if (window == nullptr)
    runtimeError(
      "failed to create a window with width "
      + std::to_string(width) + " and height "
      + std::to_string(height));

  // Store callbacks in window user pointer
  glfwSetWindowUserPointer(window, callbacks);

  // Set up all callbacks
  glfwSetMouseButtonCallback(window, onMouseButton);
  glfwSetFramebufferSizeCallback(window, onFramebufferResize);
  glfwSetScrollCallback(window, onScroll);
  glfwSetCursorPosCallback(window, onCursorPos);
  glfwSetKeyCallback(window, onKey);
  glfwSetWindowSizeLimits(window, 1, 1, GLFW_DONT_CARE, GLFW_DONT_CARE);
  glfwSetWindowCloseCallback(window, onClose);
  glfwSetWindowFocusCallback(window, onWindowFocus);

  return window;
}

void glfwRendererDestroyWindow(GLFWwindow* window)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    ::glfwDestroyWindow(window);  // Use global namespace to call GLFW's function
  }
}

void glfwProcessEvents(bool wait)
{
  fpu_scope scope(false);
  if (wait)
    glfwWaitEvents();
  else
    glfwPollEvents();
}

/**
 * Set window size.
 */
void glfwSetRenderWindow(GLFWwindow* window, int width, int height)
{
  fpu_scope scope(false);
  ::glfwSetWindowSize(window, width, height);
}

/**
 * Hide a GLFW window.
 */
void glfwRendererHideWindow(GLFWwindow* window)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    ::glfwHideWindow(window);
  }
}

/**
 * Show a GLFW window.
 */
void glfwRendererShowWindow(GLFWwindow* window)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    ::glfwShowWindow(window);
  }
}

/**
 * Set window position.
 */
void glfwRendererSetWindowPos(GLFWwindow* window, int xpos, int ypos)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    ::glfwSetWindowPos(window, xpos, ypos);
  }
}

/**
 * Read the cursor position.
 */
void glfwRendererCursorPos(GLFWwindow* window, double& xpos, double& ypos)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    ::glfwGetCursorPos(window, &xpos, &ypos);
  }
}

/**
 * Report whether the window is visible.
 */
bool glfwRendererWindowVisible(GLFWwindow* window)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    return ::glfwGetWindowAttrib(window, GLFW_VISIBLE) == GLFW_TRUE;
  }
  return false;
}

/**
 * Report whether the window's close flag is set.
 */
bool glfwRendererWindowShouldClose(GLFWwindow* window)
{
  if (window != nullptr) {
    fpu_scope scope(false);
    return ::glfwWindowShouldClose(window) == GLFW_TRUE;
  }
  return false;
}

/**
 * Terminate GLFW.
 */
void glfwRendererTerminate()
{
  fpu_scope scope(false); // Termination reaches the same window system code.
  ::glfwTerminate();
}

/**
 * Set the swap interval (vsync).  interval=0 disables vsync.
 */
void glfwRendererSwapInterval(int interval)
{
  fpu_scope scope(false);
  glfwSwapInterval(interval);
}

RenderCallbacks* glfwGetCallbacks(GLFWwindow* window)
{
  return static_cast<RenderCallbacks*>(glfwGetWindowUserPointer(window));
}

// Helper function to get action string from button/mods (uses GLFW constants)
// This is generic code that can be shared between Vulkan and OpenGL renderers
static std::string getActionString(int button, int mods)
{
  size_t Button;
  size_t nButtons = 5;
  switch(button) {
    case GLFW_MOUSE_BUTTON_LEFT:
      Button = 0;
      break;
    case GLFW_MOUSE_BUTTON_MIDDLE:
      Button = 1;
      break;
    case GLFW_MOUSE_BUTTON_RIGHT:
      Button = 2;
      break;
    default:
      Button = nButtons;
  }

  size_t Mod;
  size_t nMods = 4;

  if (mods == 0)
    Mod = 0;
  else if(mods & GLFW_MOD_SHIFT)
    Mod = 1;
  else if(mods & GLFW_MOD_CONTROL)
    Mod = 2;
  else if(mods & GLFW_MOD_ALT)
    Mod = 3;
  else
    Mod = nMods;

  if(Button < nButtons) {
    auto left = getSetting<vm::array *>("leftbutton");
    auto middle = getSetting<vm::array *>("middlebutton");
    auto right = getSetting<vm::array *>("rightbutton");
    auto wheelup = getSetting<vm::array *>("wheelup");
    auto wheeldown = getSetting<vm::array *>("wheeldown");
    vm::array* buttonArray[] = {left, middle, right, wheelup, wheeldown};
    auto a = buttonArray[Button];
    size_t size = checkArray(a);

    if(Mod < size)
      return read<std::string>(a, Mod);
  }

  return "";
}

// Export getActionString for use in renderer implementations
std::string getGLFWAction(int button, int mods)
{
  return getActionString(button, mods);
}

// Get action string for scroll wheel (button 3=wheel up, 4=wheel down)
static std::string getScrollAction(bool wheelUp)
{
  size_t Button = wheelUp ? 3 : 4;
  auto left = getSetting<vm::array *>("leftbutton");
  auto middle = getSetting<vm::array *>("middlebutton");
  auto right = getSetting<vm::array *>("rightbutton");
  auto wheelup = getSetting<vm::array *>("wheelup");
  auto wheeldown = getSetting<vm::array *>("wheeldown");
  vm::array* buttonArray[] = {left, middle, right, wheelup, wheeldown};
  auto a = buttonArray[Button];
  size_t size = checkArray(a);

  if (0 < size)
    return read<std::string>(a, 0);
  return "";
}

std::string getGLFWScrollAction(bool wheelUp)
{
  return getScrollAction(wheelUp);
}

/**
 * Generic GLFW event loop for interactive rendering.
 * This is library-agnostic and can be used by both Vulkan and OpenGL renderers.
 */
void glfwRunLoop(GLFWwindow* window,
                 std::function<bool()> shouldContinue,
                 std::function<bool()> shouldDisplay,
                 std::function<void()> doDisplay,
                 std::function<void()> processMessages,
                 std::function<std::function<void()>()> getIdleFunc,
                 std::function<bool()> shouldWait)
{
  while (shouldContinue()) {
    if (shouldDisplay()) {
      doDisplay();
    }

    if (processMessages) {
      processMessages();
    }

    if (getIdleFunc) {
      auto idleFunc = getIdleFunc();
      if (idleFunc != nullptr) {
        idleFunc();
        glfwProcessEvents(false);
      } else {
        // Use shouldWait to decide between wait and poll
        glfwProcessEvents(shouldWait && shouldWait());
      }
    } else {
      glfwProcessEvents(false);
    }
  }
}

} // namespace camp

void *postEmptyEvent(void *)
{
  // Only wakes the event loop a redisplay waits in, so it enters no driver and
  // does no floating point work: the session's trap policy stands (#667).
  glfwPostEmptyEvent();
  return NULL;
}

#endif // HAVE_RENDERER
