#pragma once

#ifdef HAVE_LIBGLFW

#include <GLFW/glfw3.h>
#include <string>

#include "fpu.h"

void *postEmptyEvent(void *);

namespace camp
{

/**
 * Calls fn with the primary monitor while FPU traps are masked (#667), because
 * GLFW enters the window system here.  Returns false, with fn uncalled, when
 * there is no primary monitor.  Keep Asymptote's own arithmetic outside fn so
 * that it still traps.
 */
template <typename F>
bool glfwRendererPrimaryMonitor(F fn)
{
  fpu_scope scope(false);
  glfwInit();
  GLFWmonitor* monitor = glfwGetPrimaryMonitor();
  if(monitor == nullptr)
    return false;
  fn(monitor);
  return true;
}

/**
 * Virtual interface for renderer callbacks.
 * Derived renderers (AsyVkRender, AsyGLRender) implement this interface
 * to handle GLFW window events in a renderer-specific way.
 */
struct RenderCallbacks
{
    virtual ~RenderCallbacks() = default;

    virtual void onMouseButton(int button, int action, int mods) = 0;
    virtual void onFramebufferResize(int width, int height) = 0;
    virtual void onScroll(double xoffset, double yoffset) = 0;
    virtual void onCursorPos(double xpos, double ypos) = 0;
    virtual void onKey(int key, int scancode, int action, int mods) = 0;
    virtual void onWindowFocus(int focused) = 0;
    virtual void onClose() = 0;
};

// Forward declaration
class AsyRender;

/**
 * Initialize GLFW window with the given dimensions and title.
 * Sets up all callback functions using the provided RenderCallbacks interface.
 */
GLFWwindow* glfwCreateRenderWindow(int width, int height, const std::string& title,
                                    RenderCallbacks* callbacks);

/**
 * Destroy a window, masking FPU traps around GLFW.  Named apart from GLFW's
 * own glfwDestroyWindow so that calls inside camp are not ambiguous.
 */
void glfwRendererDestroyWindow(GLFWwindow* window);

/**
 * Process pending events, first waiting for one if wait is true.
 * FPU traps are masked in GLFW but not in the RenderCallbacks it invokes.
 */
void glfwProcessEvents(bool wait);

/**
 * Get RenderCallbacks from GLFW window user pointer.
 */
RenderCallbacks* glfwGetCallbacks(GLFWwindow* window);

/**
 * Get action string from button/mods combination.
 * Shared utility for renderer callback implementations.
 */
std::string getGLFWAction(int button, int mods);
std::string getGLFWScrollAction(bool wheelUp);

/**
 * Generic GLFW event loop for interactive rendering.
 * @param window GLFW window
 * @param shouldContinue Function that returns true if loop should continue
 * @param shouldDisplay Function that returns true if frame should be displayed
 * @param doDisplay Function to call to display a frame
 * @param processMessages Function to call to process pending messages (optional)
 * @param getIdleFunc Function that returns current idle function (optional)
 * @param shouldWait Function that returns true if glfwWaitEvents should be used (optional)
 */
void glfwRunLoop(GLFWwindow* window,
                 std::function<bool()> shouldContinue,
                 std::function<bool()> shouldDisplay,
                 std::function<void()> doDisplay,
                 std::function<void()> processMessages = nullptr,
                 std::function<std::function<void()>()> getIdleFunc = nullptr,
                 std::function<bool()> shouldWait = nullptr);

/**
 * Set window size, masking FPU traps around GLFW.
 */
void glfwSetRenderWindow(GLFWwindow* window, int width, int height);

/**
 * Hide a GLFW window, masking FPU traps around GLFW.
 */
void glfwRendererHideWindow(GLFWwindow* window);

/**
 * Show a GLFW window, masking FPU traps around GLFW.
 */
void glfwRendererShowWindow(GLFWwindow* window);

/**
 * Set window position, masking FPU traps around GLFW.
 */
void glfwRendererSetWindowPos(GLFWwindow* window, int xpos, int ypos);

/**
 * Read the cursor position, masking FPU traps around GLFW.
 */
void glfwRendererCursorPos(GLFWwindow* window, double& xpos, double& ypos);

/**
 * Report whether a window is mapped on screen, masking FPU traps around GLFW.
 * False when there is no window.
 */
bool glfwRendererWindowVisible(GLFWwindow* window);

/**
 * Report whether the close flag is set for a window.  GLFW answers from a
 * cached flag rather than the window system, so no traps are avoided here; it
 * is wrapped so that mainLoop() makes no direct GLFW calls (#667).
 * False when there is no window.
 */
bool glfwRendererWindowShouldClose(GLFWwindow* window);

/**
 * Shut GLFW down.  Termination reaches the same window system code as the
 * calls above, so FPU traps are masked around it too.
 */
void glfwRendererTerminate();

/**
 * Set the swap interval (vsync).  interval=0 disables vsync.
 */
void glfwRendererSwapInterval(int interval);

} // namespace camp

#endif // HAVE_RENDERER
