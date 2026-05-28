const DBusers = require("../models/DbUserModel");

exports.findUserByUsername = (username) => {
  return DBusers.findOne({ username }).exec();
};

exports.createUser = (data) => {
  const user = new DBusers(data);
  return user.save();
};

exports.findUserById = (id) => {
  return DBusers.findById(id).select("-password").exec();
};
