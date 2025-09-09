#
# Régression linéaire
#

#
# 0 neurone caché, 1 sortie linéaire
#

# 1
Data = read.table("Regression.dat", header=TRUE)
x = Data[,1]
y = Data[,2]

# 2
loss = function(w) {
     z = w[1] + w[2]*x
     sum((z-y)**2)
}

# 3
w = c(0,0)
result = optim(w, loss, method="BFGS")
print(result$value)
w = result$par

# 4
ytrue = cos(x) + 0.1*x**2
plot(x, ytrue,ty='l',col="red")
points(x, y, col="blue", pch="+")
ypred =  w[1] + w[2]*x
points(x, ypred, col="orange")

#
# Régression non linéaire
#

#
# 2 neurones cachés, sortie linéaire
#
loss = function(w) {
     y1 = w[1] + w[2]*x
     z1 = 1./(1+exp(-y1))
     y2 = w[3] + w[4]*x
     z2 = 1./(1+exp(-y2))
     z = w[5] + w[6]*z1 + w[7]*z2
     sum((z-y)**2)
}

w = rep(0,7)
# ou
w = rnorm(7)
result = optim(w, loss, method="BFGS")
result$value
w = result$par

model = function(w) {
     y1 = w[1] + w[2]*x
     z1 = activation(y1)
     y2 = w[3] + w[4]*x
     z2 = activation(y2)
     w[5] + w[6]*z1 + w[7]*z2
}

ypred = model(w)  
plot(x,ytrue,ty='l',col="red")
points(x,yobs, col="blue", pch="+")
ypred = model(w)  
points(x,ypred, col="orange")

#
# 2 neurones cachés, sortie linéaire, mieux programmé
#
#
# 1
activation = function(x) {
     1./(1+exp(-x))
}

model = function(w) {
     y1 = w[1] + w[2]*x
     z1 = activation(y1)
     y2 = w[3] + w[4]*x
     z2 = activation(y2)
     w[5] + w[6]*z1 + w[7]*z2
}

# 2
loss = function(w) {
     z = model(w)
     sum((z-y)**2)
}

# 3 et 4
w = rep(0,7) # ou
w = rnorm(7)
result = optim(w, loss, method="BFGS")
result$value
w = result$par
ypred = model(w)  

plot(x,ytrue,ty='l',col="red")
lines(x,y, col="blue")
points(x,ypred, col="orange")

# 5: 3 neurones cachés, sortie linéaire

model = function(w) {
     y1 = w[1] + w[2]*x
     z1 = activation(y1)
     y2 = w[3] + w[4]*x
     z2 = activation(y2)
     y3 = w[5] + w[6]*x
     z3 = activation(y3)
     w[7] + w[8]*z1 + w[9]*z2 + w[10]*z3
}

w = rnorm(10)
result = optim(w, loss, method="BFGS")
ypred = model(result$par)  
plot(x,ytrue,ty='l',col="red")
lines(x,y, col="blue")
points(x,ypred, col="orange")

#
# Le perceptron
#
#
# 0 neurone caché, sortie sigmoide
#

# 1
Data = read.table("Classification.dat", header=TRUE)
X = Data[,1:2]
y = Data[,3]

# 2 
model = function(w) {
     y = w[1] + w[2]*X[,1] + w[3]*X[,2]
     z = 1./(1+exp(-y))
     z
}

# 3
loss = function(w) {
     z = model(w)
     sum(-y*log(z)-(1-y)*log(1-z))
}

w = c(0,0,0)
# ou bien
w = rnorm(3)
result = optim(w, loss, method="BFGS")
result$value
w = result$par
z = model(w)
ypred = ifelse(test=z>=0.5, yes=0, no=1)

# 4
plot(X[,1], X[,2], pch="+", col=y)
points(X[,1], X[,2], col=ypred+1)

# 5
table(ypred,y)

# 6
plot(x,y,ty="n", xlab="x", ylab="y")
cols = c("blue", "red")
points(x,y, col=cols[label], pch=20)
points(x,ypred, col=cols[label], pch=19)

#
# 2 neurones cachés, sortie softmax
#
# 1
library(nnet)
Y=class.ind(y)

# 2
activation = function(x) {
    1./(1.+exp(-x))
}

model = function(w) {
     y1 = w[1] + w[2]*X[,1] + w[3]*X[,2]
     y1 = activation(y1)
     y2 = w[4] + w[5]*X[,1] + w[6]*X[,2]
     y2 = activation(y2)
     z1 = w[7] + w[8]*y1 + w[9]*y2
     z2 = w[10] + w[11]*y1 + w[12]*y2
     cbind(exp(z1)/(exp(z1)+exp(z2)), exp(z2)/(exp(z1)+exp(z2)))
}

# 4
loss = function(w) {
     z = model(w)
     sum(-Y[,1]*log(z[,1])-Y[,2]*log(z[,2]))
}

# 5
w = rnorm(12)
result = optim(w, loss, method="BFGS")
result$value
w = result$par
z = model(w)
ypred = max.col(z)

# 6
cols = c("blue", "red")
plot(X[,1], X[,2], col = y+1, xlab="x", ylab="y")
points(X[,1], X[,2], col = ypred+1, pch=20)
 
# 7
table(ypred,y)

#
#
net = nnet(X,Y,size=2,softmax=TRUE)
output = predict(net,X)
ypred = max.col(output)
table(max.col(predict(net,X)),y)

