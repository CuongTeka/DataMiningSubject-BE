const jwt = require("jsonwebtoken");
const authService = require("../services/authService");

const COOKIE_OPTIONS = {
  httpOnly: true,
  secure: process.env.NODE_ENV === "production",
  sameSite: "strict",
  maxAge: 24 * 60 * 60 * 1000,
};

// POST /auth/register
exports.register = (req, res, next) => {
  const { username, password, role } = req.body;

  if (!username || !password) {
    return res.status(400).json({ message: "Username and password required" });
  }

  authService.findUserByUsername(username)
    .then((existing) => {
      if (existing) {
        return res.status(409).json({ message: "Username already exists" });
      }

      return authService.createUser({ username, password, role: role || 0 })
        .then((user) => {
          const token = jwt.sign(
            { id: user._id, username: user.username, role: user.role },
            process.env.JWT_SECRET,
            { expiresIn: "24h" }
          );

          res.cookie("token", token, COOKIE_OPTIONS);
          res.status(201).json({
            message: "Registered successfully",
            user: { id: user._id, username: user.username, role: user.role },
          });
        });
    })
    .catch(next);
};

// POST /auth/login
exports.login = (req, res, next) => {
  const { username, password } = req.body;

  if (!username || !password) {
    return res.status(400).json({ message: "Username and password required" });
  }

  authService.findUserByUsername(username)
    .then((user) => {
      if (!user) {
        return res.status(401).json({ message: "Invalid credentials" });
      }

      return user.comparePassword(password)
        .then((isMatch) => {
          if (!isMatch) {
            return res.status(401).json({ message: "Invalid credentials" });
          }

          const token = jwt.sign(
            { id: user._id, username: user.username, role: user.role },
            process.env.JWT_SECRET,
            { expiresIn: "24h" }
          );

          res.cookie("token", token, COOKIE_OPTIONS);
          res.json({
            message: "Logged in successfully",
            user: { id: user._id, username: user.username, role: user.role },
          });
        });
    })
    .catch(next);
};

// POST /auth/logout
exports.logout = (req, res) => {
  res.clearCookie("token", COOKIE_OPTIONS);
  res.json({ message: "Logged out successfully" });
};

// GET /auth/me
exports.me = (req, res, next) => {
  authService.findUserById(req.user.id)
    .then((user) => {
      if (!user) {
        return res.status(404).json({ message: "User not found" });
      }
      res.json({ user });
    })
    .catch(next);
};
