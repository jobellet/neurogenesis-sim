use crate::jsmath::JsMath;
use crate::params::receptor_index;
use crate::tissue::{FieldDef, Tissue};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};
#[derive(Clone, Debug)]
pub enum VarKind {
X, Y, Z,
Type, Region, Role, Io, Sign, Gen, Cycling, Birth, Btime, Parent, Clone, Tx, Alive, N,
InDeg, OutDeg,
/// the genome's da_cut gene (absent = 0.25), batch da2
DaCut,
Expr(usize),
Field(String),
Rec(usize),
Zero,
}
#[derive(Clone, Copy, Debug)]
pub enum BinOp {
Or, And, Eq, Ne, Lt, Le, Gt, Ge, Add, Sub, Mul, Div, Rem, Pow,
}
#[derive(Clone, Copy, Debug)]
pub enum UnOp {
Neg, Not,
}
#[derive(Clone, Copy, Debug)]
pub enum Func {
Abs, Min, Max, Exp, Log, Sqrt, Sin, Cos, Tanh, Floor, Round, Pow, Clamp, Step, Gauss, Sigmoid,
}
#[derive(Clone, Debug)]
pub enum ExprNode {
Num(f64),
Var(VarKind),
ExprDyn(Box<ExprNode>),
Unary(UnOp, Box<ExprNode>),
Binary(BinOp, Box<ExprNode>, Box<ExprNode>),
Ternary(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
Call(Func, Vec<ExprNode>),
}
#[derive(Clone, Debug)]
pub struct Expr {
pub root: ExprNode,
pub needs_deg: bool,
}
static CACHE: OnceLock<RwLock<HashMap<String, Arc<Expr>>>> = OnceLock::new();
pub fn compile_expr(src: &str) -> Result<Option<Arc<Expr>>, String> {
let s = src.trim();
if s.is_empty() {
return Ok(None);
}
let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
if let Ok(guard) = cache.read() {
if let Some(e) = guard.get(s) {
return Ok(Some(Arc::clone(e)));
}
}
let toks = tokenize(s)?;
let mut p = Parser { toks, pos: 0, needs_deg: false };
let root = p.ternary()?;
if p.pos < p.toks.len() {
return Err(format!("unexpected token \"{}\" in \"{}\"", p.toks[p.pos], s));
}
let expr = Arc::new(Expr { root, needs_deg: p.needs_deg });
if let Ok(mut guard) = cache.write() {
guard.insert(s.to_string(), Arc::clone(&expr));
}
Ok(Some(expr))
}
fn tokenize(s: &str) -> Result<Vec<String>, String> {
let bytes = s.as_bytes();
let mut out = Vec::new();
let mut i = 0;
while i < bytes.len() {
let c = bytes[i] as char;
if c.is_ascii_whitespace() {
i += 1;
continue;
}
// Two-char operators
if i + 1 < bytes.len() {
let two = &s[i..i + 2];
if matches!(two, "&&" | "||" | "==" | "!=" | "<=" | ">=") {
out.push(two.to_string());
i += 2;
continue;
}
}
// Number
if c.is_ascii_digit() || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit()) {
let start = i;
let mut seen_dot = c == '.';
i += 1;
while i < bytes.len() {
let ch = bytes[i] as char;
if ch.is_ascii_digit() {
i += 1;
} else if ch == '.' && !seen_dot {
seen_dot = true;
i += 1;
} else if ch == 'e' || ch == 'E' {
i += 1;
if i < bytes.len() && matches!(bytes[i] as char, '+' | '-') {
i += 1;
}
} else {
break;
}
}
out.push(s[start..i].to_string());
continue;
}
// Identifier
if c.is_ascii_alphabetic() || c == '_' {
let start = i;
i += 1;
while i < bytes.len() {
let ch = bytes[i] as char;
if ch.is_ascii_alphanumeric() || ch == '_' {
i += 1;
} else {
break;
}
}
out.push(s[start..i].to_string());
continue;
}
// Single-char punctuator/operator
if "+-*/%^<>!(),?:[]".contains(c) {
out.push(c.to_string());
i += 1;
continue;
}
return Err(format!("cannot read \"{}\"", &s[i..]));
}
Ok(out)
}
struct Parser {
toks: Vec<String>,
pos: usize,
needs_deg: bool,
}
impl Parser {
fn peek(&self) -> Option<&str> {
self.toks.get(self.pos).map(|s| s.as_str())
}
fn next(&mut self) -> Option<String> {
if self.pos < self.toks.len() {
let s = self.toks[self.pos].clone();
self.pos += 1;
Some(s)
} else {
None
}
}
fn expect(&mut self, t: &str) -> Result<(), String> {
if self.peek() == Some(t) {
self.pos += 1;
Ok(())
} else {
Err(format!("expected \"{}\"", t))
}
}
fn ternary(&mut self) -> Result<ExprNode, String> {
let c = self.bin_level(0)?;
if self.peek() == Some("?") {
self.pos += 1;
let a = self.ternary()?;
self.expect(":")?;
let b = self.ternary()?;
Ok(ExprNode::Ternary(Box::new(c), Box::new(a), Box::new(b)))
} else {
Ok(c)
}
}
fn bin_level(&mut self, level: usize) -> Result<ExprNode, String> {
if level == 6 {
return self.unary();
}
let mut lhs = self.bin_level(level + 1)?;
while let Some(op) = self.peek().and_then(|t| match (level, t) {
(0, "||") => Some(BinOp::Or),
(1, "&&") => Some(BinOp::And),
(2, "==") => Some(BinOp::Eq),
(2, "!=") => Some(BinOp::Ne),
(3, "<") => Some(BinOp::Lt),
(3, "<=") => Some(BinOp::Le),
(3, ">") => Some(BinOp::Gt),
(3, ">=") => Some(BinOp::Ge),
(4, "+") => Some(BinOp::Add),
(4, "-") => Some(BinOp::Sub),
(5, "*") => Some(BinOp::Mul),
(5, "/") => Some(BinOp::Div),
(5, "%") => Some(BinOp::Rem),
_ => None,
}) {
self.pos += 1;
let rhs = self.bin_level(level + 1)?;
lhs = ExprNode::Binary(op, Box::new(lhs), Box::new(rhs));
}
Ok(lhs)
}
fn unary(&mut self) -> Result<ExprNode, String> {
match self.peek() {
Some("-") => { self.pos += 1; Ok(ExprNode::Unary(UnOp::Neg, Box::new(self.unary()?))) }
Some("!") => { self.pos += 1; Ok(ExprNode::Unary(UnOp::Not, Box::new(self.unary()?))) }
Some("+") => { self.pos += 1; self.unary() }
_ => self.power(),
}
}
fn power(&mut self) -> Result<ExprNode, String> {
let base = self.primary()?;
if self.peek() == Some("^") {
self.pos += 1;
let exp = self.unary()?;
Ok(ExprNode::Binary(BinOp::Pow, Box::new(base), Box::new(exp)))
} else {
Ok(base)
}
}
fn primary(&mut self) -> Result<ExprNode, String> {
let t = self.next().ok_or_else(|| "expression ends too early".to_string())?;
let first = t.as_bytes()[0] as char;
if first.is_ascii_digit() || first == '.' {
let v: f64 = t.parse().map_err(|_| format!("bad number \"{}\"", t))?;
return Ok(ExprNode::Num(v));
}
if t == "(" {
let e = self.ternary()?;
self.expect(")")?;
return Ok(e);
}
if first.is_ascii_alphabetic() || first == '_' {
if self.peek() == Some("(") {
self.pos += 1;
let mut args = Vec::new();
if self.peek() != Some(")") {
args.push(self.ternary()?);
while self.peek() == Some(",") {
self.pos += 1;
args.push(self.ternary()?);
}
}
self.expect(")")?;
let f = match t.as_str() {
"abs" => Func::Abs,
"min" => Func::Min,
"max" => Func::Max,
"exp" => Func::Exp,
"log" => Func::Log,
"sqrt" => Func::Sqrt,
"sin" => Func::Sin,
"cos" => Func::Cos,
"tanh" => Func::Tanh,
"floor" => Func::Floor,
"round" => Func::Round,
"pow" => Func::Pow,
"clamp" => Func::Clamp,
"step" => Func::Step,
"gauss" => Func::Gauss,
"sigmoid" => Func::Sigmoid,
_ => return Err(format!("unknown function \"{}\"", t)),
};
return Ok(ExprNode::Call(f, args));
}
if self.peek() == Some("[") {
self.pos += 1;
let ix = self.ternary()?;
self.expect("]")?;
return Ok(ExprNode::ExprDyn(Box::new(ix)));
}
match t.as_str() {
"pi" => return Ok(ExprNode::Num(std::f64::consts::PI)),
"true" => return Ok(ExprNode::Num(1.0)),
"false" => return Ok(ExprNode::Num(0.0)),
"x" => return Ok(ExprNode::Var(VarKind::X)),
"y" => return Ok(ExprNode::Var(VarKind::Y)),
"z" => return Ok(ExprNode::Var(VarKind::Z)),
"type" => return Ok(ExprNode::Var(VarKind::Type)),
"region" => return Ok(ExprNode::Var(VarKind::Region)),
"role" => return Ok(ExprNode::Var(VarKind::Role)),
"io" => return Ok(ExprNode::Var(VarKind::Io)),
"sign" => return Ok(ExprNode::Var(VarKind::Sign)),
"gen" => return Ok(ExprNode::Var(VarKind::Gen)),
"cycling" => return Ok(ExprNode::Var(VarKind::Cycling)),
"birth" => return Ok(ExprNode::Var(VarKind::Birth)),
"btime" => return Ok(ExprNode::Var(VarKind::Btime)),
"parent" => return Ok(ExprNode::Var(VarKind::Parent)),
"clone" => return Ok(ExprNode::Var(VarKind::Clone)),
"tx" => return Ok(ExprNode::Var(VarKind::Tx)),
"alive" => return Ok(ExprNode::Var(VarKind::Alive)),
"N" => return Ok(ExprNode::Var(VarKind::N)),
"da_cut" => return Ok(ExprNode::Var(VarKind::DaCut)),
"in_deg" => { self.needs_deg = true; return Ok(ExprNode::Var(VarKind::InDeg)); }
"out_deg" => { self.needs_deg = true; return Ok(ExprNode::Var(VarKind::OutDeg)); }
_ => {
if let Some(rest) = t.strip_prefix('e') {
if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
if let Ok(k) = rest.parse::<usize>() {
return Ok(ExprNode::Var(VarKind::Expr(k)));
}
}
}
if let Some(rest) = t.strip_prefix("field_") {
return Ok(ExprNode::Var(VarKind::Field(rest.to_string())));
}
if let Some(rest) = t.strip_prefix("rec_") {
if let Some(r) = receptor_index(rest) {
return Ok(ExprNode::Var(VarKind::Rec(r)));
}
}
return Ok(ExprNode::Var(VarKind::Zero));
}
}
}
Err(format!("unexpected \"{}\"", t))
}
}
#[inline]
fn eval_func(f: Func, args: &[f64]) -> f64 {
let a = |i: usize| args.get(i).copied().unwrap_or(0.0);
match f {
Func::Abs => a(0).abs(),
Func::Min => args.iter().copied().fold(f64::INFINITY, f64::min),
Func::Max => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
Func::Exp => a(0).jexp(),
Func::Log => a(0).jln(),
Func::Sqrt => a(0).sqrt(),
Func::Sin => a(0).jsin(),
Func::Cos => a(0).jcos(),
Func::Tanh => a(0).jtanh(),
Func::Floor => a(0).floor(),
Func::Round => a(0).round(),
Func::Pow => a(0).jpowf(a(1)),
Func::Clamp => a(0).clamp(a(1), a(2)),
Func::Step => if a(0) > 0.0 { 1.0 } else { 0.0 },
Func::Gauss => { let x = a(0); let s = a(1); (-x * x / (2.0 * s * s)).jexp() }
Func::Sigmoid => 1.0 / (1.0 + (-a(0)).jexp()),
}
}
#[inline]
fn eval_bin(op: BinOp, a: f64, b: f64) -> f64 {
match op {
BinOp::Or => if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 },
BinOp::And => if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 },
BinOp::Eq => if a == b { 1.0 } else { 0.0 },
BinOp::Ne => if a != b { 1.0 } else { 0.0 },
BinOp::Lt => if a < b { 1.0 } else { 0.0 },
BinOp::Le => if a <= b { 1.0 } else { 0.0 },
BinOp::Gt => if a > b { 1.0 } else { 0.0 },
BinOp::Ge => if a >= b { 1.0 } else { 0.0 },
BinOp::Add => a + b,
BinOp::Sub => a - b,
BinOp::Mul => a * b,
BinOp::Div => a / b,
BinOp::Rem => a % b,
BinOp::Pow => a.jpowf(b),
}
}
impl Expr {
/// The value for a cell known only by its role and io (every other variable 0): whether a projection's source can be a
/// given sensory cell, without growing a brain.
pub fn eval_role_io(&self, role: f64, io: f64) -> f64 {
eval_node_ri(&self.root, role, io)
}
#[inline]
pub fn eval_xyz(&self, x: f64, y: f64, z: f64) -> f64 {
eval_node_xyz(&self.root, x, y, z)
}
#[inline]
pub fn eval_cell(
&self,
t: &Tissue,
i: usize,
in_deg: Option<&[i32]>,
out_deg: Option<&[i32]>,
) -> f64 {
eval_node_cell(&self.root, t, i, in_deg, out_deg)
}
}
fn eval_node_ri(node: &ExprNode, role: f64, io: f64) -> f64 {
match node {
ExprNode::Num(v) => *v,
ExprNode::Var(VarKind::Role) => role,
ExprNode::Var(VarKind::Io) => io,
ExprNode::Var(_) => 0.0,
ExprNode::ExprDyn(_) => 0.0,
ExprNode::Unary(UnOp::Neg, e) => -eval_node_ri(e, role, io),
ExprNode::Unary(UnOp::Not, e) => if eval_node_ri(e, role, io) != 0.0 { 0.0 } else { 1.0 },
ExprNode::Binary(op, l, r) => {
let lv = eval_node_ri(l, role, io);
match op {
BinOp::And if lv == 0.0 => 0.0,
BinOp::Or if lv != 0.0 => 1.0,
_ => eval_bin(*op, lv, eval_node_ri(r, role, io)),
}
}
ExprNode::Ternary(c, a, b) => if eval_node_ri(c, role, io) != 0.0 { eval_node_ri(a, role, io) } else { eval_node_ri(b, role, io) },
ExprNode::Call(f, args) => {
let vals: Vec<f64> = args.iter().map(|e| eval_node_ri(e, role, io)).collect();
eval_func(*f, &vals)
}
}
}
fn eval_node_xyz(node: &ExprNode, x: f64, y: f64, z: f64) -> f64 {
match node {
ExprNode::Num(v) => *v,
ExprNode::Var(VarKind::X) => x,
ExprNode::Var(VarKind::Y) => y,
ExprNode::Var(VarKind::Z) => z,
ExprNode::Var(_) => 0.0,
ExprNode::ExprDyn(_) => 0.0,
ExprNode::Unary(UnOp::Neg, e) => -eval_node_xyz(e, x, y, z),
ExprNode::Unary(UnOp::Not, e) => if eval_node_xyz(e, x, y, z) != 0.0 { 0.0 } else { 1.0 },
ExprNode::Binary(op, l, r) => {
let lv = eval_node_xyz(l, x, y, z);
match op {
BinOp::And if lv == 0.0 => 0.0,
BinOp::Or if lv != 0.0 => 1.0,
_ => eval_bin(*op, lv, eval_node_xyz(r, x, y, z)),
}
}
ExprNode::Ternary(c, a, b) => {
if eval_node_xyz(c, x, y, z) != 0.0 {
eval_node_xyz(a, x, y, z)
} else {
eval_node_xyz(b, x, y, z)
}
}
ExprNode::Call(f, args) => {
let vals: Vec<f64> = args.iter().map(|e| eval_node_xyz(e, x, y, z)).collect();
eval_func(*f, &vals)
}
}
}
fn eval_node_cell(
node: &ExprNode,
t: &Tissue,
i: usize,
in_deg: Option<&[i32]>,
out_deg: Option<&[i32]>,
) -> f64 {
match node {
ExprNode::Num(v) => *v,
ExprNode::Var(k) => match k {
VarKind::X => t.x[i],
VarKind::Y => t.y[i],
VarKind::Z => t.z[i],
VarKind::Type => t.typ[i] as f64,
VarKind::Region => t.region[i] as f64,
VarKind::Role => t.role[i] as f64,
VarKind::Io => t.io[i] as f64,
VarKind::Sign => t.sign[i] as f64,
VarKind::Gen => t.gen[i] as f64,
VarKind::Cycling => t.cyc[i] as f64,
VarKind::Birth => t.birth[i],
VarKind::Btime => t.btime[i],
VarKind::Parent => t.parent[i] as f64,
VarKind::Clone => t.clone[i] as f64,
VarKind::Tx => t.tx[i] as f64,
VarKind::Alive => t.alive[i] as f64,
VarKind::N => t.n as f64,
VarKind::InDeg => in_deg.map(|d| d[i] as f64).unwrap_or(0.0),
VarKind::OutDeg => out_deg.map(|d| d[i] as f64).unwrap_or(0.0),
VarKind::DaCut => t.da_cut.unwrap_or(0.25),
VarKind::Expr(c) => t.expr[i].get(*c).copied().unwrap_or(0.0),
VarKind::Rec(r) => t.rec[i][*r],
VarKind::Field(name) => match t.fields.get(name) {
Some(FieldDef::Analytic(e)) => e.eval_xyz(t.x[i], t.y[i], t.z[i]),
Some(FieldDef::Cue(c)) => c.eval(t.x[i], t.y[i], t.z[i]),
None => 0.0,
},
VarKind::Zero => 0.0,
},
ExprNode::ExprDyn(ix) => {
let k = eval_node_cell(ix, t, i, in_deg, out_deg).floor() as isize;
if k >= 0 {
t.expr[i].get(k as usize).copied().unwrap_or(0.0)
} else {
0.0
}
}
ExprNode::Unary(UnOp::Neg, e) => -eval_node_cell(e, t, i, in_deg, out_deg),
ExprNode::Unary(UnOp::Not, e) => if eval_node_cell(e, t, i, in_deg, out_deg) != 0.0 { 0.0 } else { 1.0 },
ExprNode::Binary(op, l, r) => {
let lv = eval_node_cell(l, t, i, in_deg, out_deg);
match op {
BinOp::And if lv == 0.0 => 0.0,
BinOp::Or if lv != 0.0 => 1.0,
_ => eval_bin(*op, lv, eval_node_cell(r, t, i, in_deg, out_deg)),
}
}
ExprNode::Ternary(c, a, b) => {
if eval_node_cell(c, t, i, in_deg, out_deg) != 0.0 {
eval_node_cell(a, t, i, in_deg, out_deg)
} else {
eval_node_cell(b, t, i, in_deg, out_deg)
}
}
ExprNode::Call(f, args) => {
let vals: Vec<f64> = args.iter().map(|e| eval_node_cell(e, t, i, in_deg, out_deg)).collect();
eval_func(*f, &vals)
}
}
}
