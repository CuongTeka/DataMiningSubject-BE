const User = require("../models/UserModel");

exports.findAll = (page, limit) => {
  return User.countDocuments().exec()
    .then((total) => {
      return User.find()
        .skip((page - 1) * limit)
        .limit(limit)
        .exec()
        .then((users) => ({ total, users }));
    });
};

exports.findByUserId = (user_id) => {
  return User.findOne({ user_id }).exec();
};

exports.create = (data) => {
  const user = new User(data);
  return user.save();
};

exports.updateByUserId = (user_id, data) => {
  return User.findOneAndUpdate({ user_id }, data, {
    new: true,
    runValidators: true,
  }).exec();
};

exports.deleteByUserId = (user_id) => {
  return User.findOneAndDelete({ user_id }).exec();
};
