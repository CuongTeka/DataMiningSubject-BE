const userService = require("../services/userService");

// GET /users
exports.getAll = (req, res, next) => {
  const { page = 1, limit = 50 } = req.query;

  userService.findAll(parseInt(page), parseInt(limit))
    .then(({ total, users }) => {
      res.json({ total, page: parseInt(page), limit: parseInt(limit), data: users });
    })
    .catch(next);
};

// GET /users/:user_id
exports.getOne = (req, res, next) => {
  userService.findByUserId(req.params.user_id)
    .then((user) => {
      if (!user) return res.status(404).json({ message: "User not found" });
      res.json({ data: user });
    })
    .catch(next);
};

// POST /users
exports.create = (req, res, next) => {
  userService.create(req.body)
    .then((user) => {
      res.status(201).json({ message: "User created", data: user });
    })
    .catch(next);
};

// PUT /users/:user_id
exports.update = (req, res, next) => {
  userService.updateByUserId(req.params.user_id, req.body)
    .then((user) => {
      if (!user) return res.status(404).json({ message: "User not found" });
      res.json({ message: "User updated", data: user });
    })
    .catch(next);
};

// DELETE /users/:user_id
exports.remove = (req, res, next) => {
  userService.deleteByUserId(req.params.user_id)
    .then((user) => {
      if (!user) return res.status(404).json({ message: "User not found" });
      res.json({ message: "User deleted" });
    })
    .catch(next);
};
