"""Brings the viewer window to the front on macOS."""
import ctypes
import ctypes.util
import sys


def bring_to_front():
    """Make this process the active app. macOS does not do this by itself for
    programs started from a terminal. Does nothing on other systems."""
    if sys.platform != "darwin":
        return
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(receiver, message, result, *arguments):
        """Objective-C call; arguments are (ctype, value) pairs."""
        types = [ctype for ctype, _ in arguments]
        function = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *types)
        return function(("objc_msgSend", objc))(
            receiver, objc.sel_registerName(message), *(value for _, value in arguments))

    app = send(objc.objc_getClass(b"NSApplication"), b"sharedApplication", ctypes.c_void_p)
    send(app, b"activateIgnoringOtherApps:", None, (ctypes.c_bool, True))
