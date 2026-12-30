#pragma once

#include <atomic>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>


/**
 * @brief Maintain a keyboard reading thread and expose the latest key value.
 *
 * FlashMimic real-G1 patch for unitree_rl_lab (deploy/include/isaaclab/devices/keyboard/keyboard.h):
 *  - Skip spawning reader thread when stdin is not a TTY (e.g. detached `</dev/null`),
 *    preventing a 100% CPU busy-spin on EOF that starved ORT inference core 4 on Jetson Orin.
 *  - Check read() <= 0 to exit cleanly on EOF/error.
 *  - Guard _key with std::mutex to eliminate data races with the 1 kHz FSM thread.
 */
class Keyboard
{
public:
  Keyboard()
  {
    _has_tty = (isatty(fileno(stdin)) != 0);
    if (!_has_tty) {
      return;
    }

    tcgetattr( fileno( stdin ), &_oldSettings );
    _newSettings = _oldSettings;
    _oldSettings.c_lflag |= ( ICANON |  ECHO);
    _newSettings.c_lflag &= (~ICANON & ~ECHO);

    _startKey();

    _thread_running.store(true, std::memory_order_release);
    _readThread = std::thread([this] {
      while (_thread_running.load(std::memory_order_acquire)) {
        _read();
      }
    });
  }

  ~Keyboard()
  {
    if (!_has_tty) {
      return;
    }
    _thread_running.store(false, std::memory_order_release);
    _pauseKey();
    if (_readThread.joinable()) {
      _readThread.join();
    }
  }

  void update()
  {
    if (!_has_tty) {
      on_pressed = false;
      on_released = false;
      return;
    }
    std::string cur_key;
    {
      std::lock_guard<std::mutex> lk(_key_mtx);
      cur_key = _key;
    }
    if(cur_key != _last_key)
    {
      on_pressed = !cur_key.empty();
      on_released = cur_key.empty();
    }
    else
    {
      on_pressed = false;
      on_released = false;
    }

    _last_key = cur_key;
  }

  std::string key() const {
    if (!_has_tty) {
      return "";
    }
    std::lock_guard<std::mutex> lk(_key_mtx);
    return _key;
  }

  std::string getString(std::string slogan)
  {
    if (!_has_tty) {
      return "";
    }
    _running.store(false, std::memory_order_release);
    _pauseKey();

    std::string stringtemp;
    std::cout << slogan << std::endl;
    std::getline(std::cin, stringtemp);

    _startKey();
    _running.store(true, std::memory_order_release);

    return stringtemp;
  }

  bool on_pressed = false;
  bool on_released = false;

private:
  bool _has_tty = false;
  std::atomic<bool> _thread_running{false};
  std::atomic<bool> _running{false};
  std::thread _readThread;
  mutable std::mutex _key_mtx;

  void _setKey(const std::string& val)
  {
    std::lock_guard<std::mutex> lk(_key_mtx);
    _key = val;
  }

  void _read()
  {
    if(!_running.load(std::memory_order_acquire))
    {
      usleep(20000);
      return;
    }

    FD_ZERO(&_fd_set);
    FD_SET( fileno(stdin), &_fd_set);

    _tv.tv_sec = 0;
    _tv.tv_usec = 80000;

    int sel = select(fileno(stdin)+1, &_fd_set, NULL, NULL, &_tv);
    if(sel > 0)
    {
      int res = read( fileno(stdin), &_c, 1 );
      if (res <= 0) {
        // EOF or error: stop reader thread instead of busy-spinning.
        _setKey("");
        _running.store(false, std::memory_order_release);
        _thread_running.store(false, std::memory_order_release);
        return;
      }

      if(_c != '\033') {
        _setKey(std::string(1, _c));
      }else{
        int m = read(fileno(stdin), &_c, 1);
        if(m > 0 && _c == '[')
        {
          m = read(fileno(stdin), &_c, 1);
          if (m > 0) {
            switch (_c)
            {
            case 'A': _setKey("up");    break;
            case 'B': _setKey("down");  break;
            case 'C': _setKey("right"); break;
            case 'D': _setKey("left");  break;
            default:  _setKey("");      break;
            }
          }
        }
      }
    }else if (sel == 0){
      _setKey("");
    } else {
      usleep(20000);
    }
  }

  void _pauseKey()
  {
    tcsetattr( fileno( stdin ), TCSANOW, &_oldSettings );
    _running.store(false, std::memory_order_release);
  }

  void _startKey()
  {
    tcsetattr( fileno( stdin ), TCSANOW, &_newSettings );
    _running.store(true, std::memory_order_release);
  }

  fd_set _fd_set;
  char _c = '\0';
  std::string _key, _last_key;

  termios _oldSettings, _newSettings;
  timeval _tv;
};
